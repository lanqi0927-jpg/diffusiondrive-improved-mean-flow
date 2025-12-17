from typing import Dict, List, Optional, Union, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_backbone import TransfuserBackbone
from navsim.agents.diffusiondrive.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from diffusers.schedulers import DDIMScheduler
from navsim.agents.diffusiondrive.modules.conditional_unet1d import ConditionalUnet1D, SinusoidalPosEmb
from navsim.agents.diffusiondrive.modules.blocks import linear_relu_ln, bias_init_with_prob, gen_sineembed_for_position, GridSampleCrossBEVAttention
from navsim.agents.diffusiondrive.modules.multimodal_loss import LossComputer
from torch.nn import TransformerDecoder, TransformerDecoderLayer

class V2TransfuserModel(nn.Module):
    """Torch module for Transfuser."""

    def __init__(self, config: TransfuserConfig):
        """
        Initializes TransFuser torch module.
        """
        super().__init__()
        # 定义 Transformer 输出查询（Query）的切分方式。
        # 1 代表轨迹查询（Trajectory Query），num_bounding_boxes 代表障碍物查询（Agent Query）
        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]

        self._config = config
        # 初始化视觉骨干网络（处理 Camera + LiDAR）
        self._backbone = TransfuserBackbone(config)
        # 定义 Key/Value 的 Embedding，用于将 BEV 特征和 Ego 状态融合
        # 8**2 (64) 是 BEV 降采样后的空间 token 数，+1 是为了给 Ego 状态留位置
        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)

        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(config.bev_features_channels, config.bev_features_channels, kernel_size=(3, 3), stride=1, padding=(1, 1), bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(config.bev_features_channels, config.num_bev_classes, kernel_size=(1, 1), stride=1, padding=0, bias=True),
            nn.Upsample(size=(config.lidar_resolution_height // 2, config.lidar_resolution_width), mode="bilinear", align_corners=False),
        )

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)
        self._agent_head = AgentHead(num_agents=config.num_bounding_boxes, d_ffn=config.tf_d_ffn, d_model=config.tf_d_model)

        self._trajectory_head = TrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
            plan_anchor_path=config.plan_anchor_path,
            config=config,
        )
        self.bev_proj = nn.Sequential(*linear_relu_ln(256, 1, 1, 320))
    

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]

        batch_size = status_feature.shape[0]

        bev_feature_upscale, bev_feature, _ = self._backbone(camera_feature, lidar_feature)
        cross_bev_feature = bev_feature_upscale
        bev_spatial_shape = bev_feature_upscale.shape[2:]
        concat_cross_bev_shape = bev_feature.shape[2:]
        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1).permute(0, 2, 1)
        status_encoding = self._status_encoding(status_feature)

        keyval = torch.concatenate([bev_feature, status_encoding[:, None]], dim=1)
        keyval += self._keyval_embedding.weight[None, ...]

        concat_cross_bev = keyval[:, :-1].permute(0, 2, 1).contiguous().view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        concat_cross_bev = F.interpolate(concat_cross_bev, size=bev_spatial_shape, mode='bilinear', align_corners=False)
        cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)

        cross_bev_feature = self.bev_proj(cross_bev_feature.flatten(-2, -1).permute(0, 2, 1))
        cross_bev_feature = cross_bev_feature.permute(0, 2, 1).contiguous().view(batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1])
        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._tf_decoder(query, keyval)

        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)
        trajectory_query, agents_query = query_out.split(self._query_splits, dim=1)

        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        trajectory = self._trajectory_head(trajectory_query, agents_query, cross_bev_feature, bev_spatial_shape, status_encoding[:, None], targets=targets, global_img=None)
        output.update(trajectory)

        agents = self._agent_head(agents_query)
        output.update(agents)

        return output


class AgentHead(nn.Module):
    def __init__(self, num_agents: int, d_ffn: int, d_model: int):
        super(AgentHead, self).__init__()
        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn
        self._mlp_states = nn.Sequential(nn.Linear(self._d_model, self._d_ffn), nn.ReLU(), nn.Linear(self._d_ffn, BoundingBox2DIndex.size()))
        self._mlp_label = nn.Sequential(nn.Linear(self._d_model, 1))

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi
        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)
        return {"agent_states": agent_states, "agent_labels": agent_labels}


class DiffMotionPlanningRefinementModule(nn.Module):
    def __init__(self, embed_dims=256, ego_fut_ts=8, ego_fut_mode=20, if_zeroinit_reg=True):
        super(DiffMotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.plan_cls_branch = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2), nn.Linear(embed_dims, 1))
        self.plan_reg_branch = nn.Sequential(nn.Linear(embed_dims, embed_dims), nn.ReLU(), nn.Linear(embed_dims, embed_dims), nn.ReLU(), nn.Linear(embed_dims, ego_fut_ts * 3))
        self.if_zeroinit_reg = False
        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_reg:
            nn.init.constant_(self.plan_reg_branch[-1].weight, 0)
            nn.init.constant_(self.plan_reg_branch[-1].bias, 0)
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.plan_cls_branch[-1].bias, bias_init)

    def forward(self, traj_feature):
        bs, ego_fut_mode, _ = traj_feature.shape
        traj_feature = traj_feature.view(bs, ego_fut_mode, -1)
        plan_cls = self.plan_cls_branch(traj_feature).squeeze(-1)
        traj_delta = self.plan_reg_branch(traj_feature)
        plan_reg = traj_delta.reshape(bs, ego_fut_mode, self.ego_fut_ts, 3)
        return plan_reg, plan_cls


class ModulationLayer(nn.Module):
    def __init__(self, embed_dims: int, condition_dims: int):
        super(ModulationLayer, self).__init__()
        self.if_zeroinit_scale = False
        self.embed_dims = embed_dims
        self.scale_shift_mlp = nn.Sequential(nn.Mish(), nn.Linear(condition_dims, embed_dims * 2))
        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_scale:
            nn.init.constant_(self.scale_shift_mlp[-1].weight, 0)
            nn.init.constant_(self.scale_shift_mlp[-1].bias, 0)

    def forward(self, traj_feature, time_embed, global_cond=None, global_img=None):
        if global_cond is not None:
            global_feature = torch.cat([global_cond, time_embed], axis=-1)
        else:
            global_feature = time_embed
        if global_img is not None:
            global_img = global_img.flatten(2, 3).permute(0, 2, 1).contiguous()
            global_feature = torch.cat([global_img, global_feature], axis=-1)
        scale_shift = self.scale_shift_mlp(global_feature)
        scale, shift = scale_shift.chunk(2, dim=-1)
        traj_feature = traj_feature * (1 + scale) + shift
        return traj_feature


class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, num_poses, d_model, d_ffn, config):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.cross_bev_attention = GridSampleCrossBEVAttention(config.tf_d_model, config.tf_num_head, num_points=num_poses, config=config, in_bev_dims=256)
        self.cross_agent_attention = nn.MultiheadAttention(config.tf_d_model, config.tf_num_head, dropout=config.tf_dropout, batch_first=True)
        self.cross_ego_attention = nn.MultiheadAttention(config.tf_d_model, config.tf_num_head, dropout=config.tf_dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(config.tf_d_model, config.tf_d_ffn), nn.ReLU(), nn.Linear(config.tf_d_ffn, config.tf_d_model))
        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.norm2 = nn.LayerNorm(config.tf_d_model)
        self.norm3 = nn.LayerNorm(config.tf_d_model)
        
        # NOTE: Using d_model as condition_dims to receive MLP output
        self.time_modulation = ModulationLayer(config.tf_d_model, config.tf_d_model)
        self.task_decoder = DiffMotionPlanningRefinementModule(embed_dims=config.tf_d_model, ego_fut_ts=num_poses, ego_fut_mode=20)

    def forward(self, traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding, global_img=None):
        traj_feature = self.cross_bev_attention(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape)
        traj_feature = traj_feature + self.dropout(self.cross_agent_attention(traj_feature, agents_query, agents_query)[0])
        traj_feature = self.norm1(traj_feature)
        traj_feature = traj_feature + self.dropout1(self.cross_ego_attention(traj_feature, ego_query, ego_query)[0])
        traj_feature = self.norm2(traj_feature)
        traj_feature = self.norm3(self.ffn(traj_feature))
        
        traj_feature = self.time_modulation(traj_feature, time_embed, global_cond=None, global_img=global_img)
        poses_reg, poses_cls = self.task_decoder(traj_feature)
        
        
        poses_reg = poses_reg + noisy_traj_points
        
        return poses_reg, poses_cls


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class CustomTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding, global_img=None):
        poses_reg_list = []
        poses_cls_list = []
        # Initialize inputs
        traj_points = noisy_traj_points
        
        for mod in self.layers:
            poses_reg, poses_cls = mod(traj_feature, traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding, global_img)
            poses_reg_list.append(poses_reg)
            poses_cls_list.append(poses_cls)
            # [CRITICAL FIX]: Clone the full 3D tensor to keep dimensions consistent for next layer
            traj_points = poses_reg.clone().detach()
            
        return poses_reg_list, poses_cls_list


class TrajectoryHead(nn.Module):
    """Trajectory prediction head with Improved Mean Flow (iMF) support."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int, plan_anchor_path: str, config: TransfuserConfig):
        # ... 初始化参数 ...
        super(TrajectoryHead, self).__init__()
        self._config = config
        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn
        self.ego_fut_mode = 20

        self.diffusion_scheduler = DDIMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", prediction_type="sample")#用于原来的DDIM
        # 加载 K-Means 聚类的 Anchors (20条典型轨迹)
        plan_anchor = np.load(plan_anchor_path)
        self.plan_anchor = nn.Parameter(torch.tensor(plan_anchor, dtype=torch.float32), requires_grad=False)
        #MLP：把锚点的几何信息（坐标经过正弦位置编码后）映射为高维特征向量 (d_model 维度
        self.plan_anchor_encoder = nn.Sequential(*linear_relu_ln(d_model, 1, 1, 512), nn.Linear(d_model, d_model))
        #初始化正弦位置编码模块，用于把时间标量t转换成一个向量
        self.sinusoidal_emb = SinusoidalPosEmb(d_model)
        use_imf = getattr(config, 'use_imf', False)#打开improved mean flow
        #这里乘2是因为论文指出，iMF 的预测不仅依赖当前时间t，还依赖参考时间r，要把t的 embedding和r的embedding Concat起来喂给网络
        time_input_dim = d_model * 2 if use_imf else d_model
        #时间特征提取器，接收上面准备好的时间输入，将其映射为最终的时间特征向量
        self.time_mlp = nn.Sequential(nn.Linear(time_input_dim, d_model * 4), nn.Mish(), nn.Linear(d_model * 4, d_model))
        #单层解码器，包含Cross-Attention（与 BEV、障碍物、自车交互）
        diff_decoder_layer = CustomTransformerDecoderLayer(num_poses=num_poses, d_model=d_model, d_ffn=d_ffn, config=config)
        #将单层解码器复制并堆叠 2 层，与论文中的级联编码器对应
        self.diff_decoder = CustomTransformerDecoder(diff_decoder_layer, 2)
        #初始化损失计算工具
        self.loss_computer = LossComputer(config)
    def _get_anchor_3d(self):
        """利用差分计算 Anchor 的真实 Heading，使其变为 (x, y, heading)"""
        with torch.no_grad():
            anchor_pos = self.plan_anchor # (20, 8, 2)
            # 计算相邻点差值
            diff = anchor_pos[:, 1:, :] - anchor_pos[:, :-1, :] # (20, 7, 2)
            # 补齐最后一个点
            last_diff = diff[:, -1:, :]
            diff = torch.cat([diff, last_diff], dim=1) # (20, 8, 2)
            # 计算 Heading
            dx, dy = diff[..., 0], diff[..., 1]
            anchor_heading = torch.atan2(dy, dx).unsqueeze(-1) # (20, 8, 1)
            # 拼接
            return torch.cat([anchor_pos, anchor_heading], dim=-1) # (20, 8, 3)
    #归一化函数
    def norm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]
        odo_info_fut_x = 2 * (odo_info_fut_x + 1.2) / 56.9 - 1
        odo_info_fut_y = 2 * (odo_info_fut_y + 20) / 46 - 1
        odo_info_fut_head = 2 * (odo_info_fut_head + 2) / 3.9 - 1
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    #反归一化
   
    def denorm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]
        odo_info_fut_x = (odo_info_fut_x + 1) / 2 * 56.9 - 1.2
        odo_info_fut_y = (odo_info_fut_y + 1) / 2 * 46 - 20
        odo_info_fut_head = (odo_info_fut_head + 1) / 2 * 3.9 - 2
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    
    def get_time_embed(self, t, r=None):#时间嵌入
        t_emb = self.sinusoidal_emb(t)#将标量时间t转换为高维向量，形状为(Batch_Size, d_model)
        use_imf = getattr(self._config, 'use_imf', False)
        if use_imf and r is not None:
            r_emb = self.sinusoidal_emb(r)#同样对参考时间 r 进行正弦位置编码，形状也是 (Batch_Size, d_model)
            combined = torch.cat([t_emb, r_emb], dim=-1)#将当前时间嵌入t_emb和参考时间嵌入r_emb在特征维度上拼接
        else:
            combined = t_emb
        return self.time_mlp(combined).unsqueeze(1)#MLP，将拼接后的宽向量融合并压缩回统一的特征维度，提取出高层的时间语义特征

    def predict_u(self, z, t, r, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img):
        bs = z.shape[0]#batch size
        ego_fut_mode = z.shape[1]#未来的轨迹模态数，对应 20 个 Anchor
        traj_pos_embed = gen_sineembed_for_position(z, hidden_dim=64).flatten(-2)#正弦位置编码函数，将物理坐标 z (BS, 20, 8, 3) 映射到高维特征空间，输入是低维坐标，输出是形状为 (BS, 20, 8, 64) 的张量，将一条轨迹（8个点）的所有几何信息压缩成一个特征向量，作为 Transformer 的 Query 输入
        #将上面生成的几何位置嵌入 traj_pos_embed 进一步映射到模型的隐藏层维度 d_model
        traj_feature = self.plan_anchor_encoder(traj_pos_embed).view(bs, ego_fut_mode, -1)
        time_embed = self.get_time_embed(t, r)#传入当前时间 t 和参考时间 r，返回形状为 (BS, 1, d_model) 的时间特征向量
        #Transformer Decoder：输入traj_feature z bev_feature time_embed，输出poses_reg_list包含了每一层解码器的预测结果
        poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, z, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding, global_img)
        #取列表的最后一个元素，即 最后一层解码器的输出，即轨迹的更新量（位置），形状 (BS, 20, 8, 3)
        return poses_reg_list[-1], poses_cls_list[-1]
    
    def compute_jvp(self, z, t, r, v, other_inputs):
        #z: 当前的轨迹状态，形状 (BS, 20, 8, 3)；t: 当前时间步；r: 参考时间步；v: 瞬时速度
        #other_inputs = (ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img)
        epsilon = 1e-2#epsilon: 一个极小的变化量。有限差分公式：f'(x)=f(x+epsilon)/epsilon
        z_physical = self.denorm_odo(z) 
        u_base_physical, _ = self.predict_u(z_physical, t, r, *other_inputs)#在当前状态 $(z, t，r，*other_inputs)下，网络预测的物理坐标
        u_base_norm = self.norm_odo(u_base_physical)#归一化
        #微扰
        z_perturbed_norm = z + epsilon * v#这里得到的是z过了epsilon的时间变化量后的新的位置
        z_perturbed_physical = self.denorm_odo(z_perturbed_norm)#反归一化
        t_perturbed = t + epsilon#总时间
        
        u_perturbed_physical, _ = self.predict_u(z_perturbed_physical, t_perturbed, r, *other_inputs)#将上述值输入网络，得到新的预测u
        u_perturbed_norm = self.norm_odo(u_perturbed_physical)#归一化
        
        u_vel_base_norm = u_base_norm - z#这里可以理解为，没有微扰的速度变化量
        u_vel_perturbed_norm = u_perturbed_norm - z_perturbed_norm#经过微扰后的速度变化量
        
        jvp_approx = (u_vel_perturbed_norm - u_vel_base_norm) / epsilon#用有限差分公式近似计算JVP
        return jvp_approx

    def forward(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, targets=None, global_img=None) -> Dict[str, torch.Tensor]:
        use_imf = getattr(self._config, 'use_imf', False)
        if self.training:
            if use_imf:
                return self.forward_train_imf(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, targets, global_img)
            else:
                return self.forward_train_legacy(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, targets, global_img)
        else:
            if use_imf:
                return self.forward_test_imf(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img)
            else:
                return self.forward_test_legacy(ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img)

    def forward_train_imf(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, targets=None, global_img=None):
        bs = ego_query.shape[0]
        device = ego_query.device
    # 1. 数据准备
        target_traj = targets["trajectory"].float() # 从数据集中读取grondtruth trajectory，8个点，x，y，heading(BS, 8, 3)
        x_gt = self.norm_odo(target_traj)   # 归一化，作为flow的目标终点(BS, 8, 3)
        anchor_3d = self._get_anchor_3d()
        plan_anchor_3d = anchor_3d.unsqueeze(0).repeat(bs, 1, 1, 1) # (BS, 20, 8, 3)
        x_0 = self.norm_odo(plan_anchor_3d) # Source (t=0)
        #计算GT trajectory与 20 个 Anchor 的 L2 距离；unsqueeze(1)：增加一个维度，利用pytorch的broadcasting机制，将1条GT trajectory与20个anchor计算
        dist = torch.linalg.norm(target_traj.unsqueeze(1)[..., :2] - self.plan_anchor[..., :2], dim=-1).mean(dim=-1)
        best_mode_idx = torch.argmin(dist, dim=-1) #沿着最后一个维度，找距离最小值
        x_gt_expanded = x_gt.unsqueeze(1).repeat(1, self.ego_fut_mode, 1, 1) # 将 GT 复制 20 份，匹配模型的输出维度 (BS, 20, 8, 3)
        #将噪声e的形状与 x_gt_expanded 一致
       # e_expanded = torch.randn_like(x_gt_expanded) 
        
        x_1 = x_gt_expanded

    # 2. Flow Matching 插值 (z_t)
        t = torch.rand((bs,), device=device)#在[0, 1]随机采样当前时间t
        # 20% 的概率强制 t=0，让模型学会 Anchor 处的准确输出
        boundary_mask = torch.rand((bs,), device=device) < 0.2
        t[boundary_mask] = 0.0
        r = torch.rand((bs,), device=device)#在[0, 1]随机采样参考时间r
        t_expanded = t.view(bs, 1, 1, 1)#对齐形状
    
        # 构建输入给网络的噪声图 z_t
        z_t = (1 - t_expanded) * x_0 + t_expanded * x_1#在训练阶段，轨迹在真值与噪声之间做线性插值
        target_v_norm = x_1 - x_0
        z_t_denorm = self.denorm_odo(z_t) #反归一化

        other_inputs = (ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img)
    
    # 3. 网络预测 u 和 v
        #输入带噪轨迹，t，r，感知特征 输出预测的u（位置）和分类分数cls_pred
        u_pred_pos_physical, cls_pred = self.predict_u(z_t_denorm, t, r, *other_inputs)
        #归一化
        u_pred_pos_norm = self.norm_odo(u_pred_pos_physical)
        #计算u（速度）
        u_pred_vel_norm = u_pred_pos_norm - x_0

    # 4. 计算 v
        if getattr(self._config, 'imf_boundary_condition', True):
            #计算瞬时速度v
            v_pred_pos_physical, _ = self.predict_u(z_t_denorm, t, t, *other_inputs)
            #归一化
            v_pred_pos_norm = self.norm_odo(v_pred_pos_physical)
            
            v_pred_vel_norm = (v_pred_pos_norm - x_0).detach()
        else:
            v_pred_vel_norm = u_pred_vel_norm.detach()

    # 5. 计算 JVP
        with torch.no_grad():
            jvp_val = self.compute_jvp(z_t, t, r, v_pred_vel_norm, other_inputs)
            jvp_val = torch.clamp(jvp_val, min=-5.0, max=5.0)

    # 6. iMF Loss 计算
        t_r_diff = (t - r).view(bs, 1, 1, 1)#将t - r的维度控制一致
        #公式: V = u + (t - r) * JVP
        V_theta = u_pred_vel_norm + t_r_diff * jvp_val
        #构造真实速度，真实速度 = 终点(e) - 起点(x_gt)
        
    
    # 7. 构建 gather 索引: (BS, 1, 8, 3)
        #准备索引张量
        best_mode_idx_gather = best_mode_idx.view(bs, 1, 1, 1).repeat(1, 1, 8, 3)
    
        #提取预测值和目标值中对应的 Best Mode
        V_theta_best = torch.gather(V_theta, 1, best_mode_idx_gather).squeeze(1)       # (BS, 8, 3)
        target_v_norm_best = torch.gather(target_v_norm, 1, best_mode_idx_gather).squeeze(1) # (BS, 8, 3)

    # 8. 计算 Loss (包含 x, y 和 heading)
        imf_loss = F.l1_loss(V_theta_best, target_v_norm_best)

    # 9. 分类 Loss
        #构建分类标签
        target_classes_onehot = torch.zeros_like(cls_pred)
        target_classes_onehot.scatter_(1, best_mode_idx.unsqueeze(1), 1)
        #计算BCE Loss
        loss_cls = self._config.trajectory_cls_weight * F.binary_cross_entropy_with_logits(cls_pred, target_classes_onehot)

    # 10. 组合 Loss
        imf_loss_weight = getattr(self._config, 'imf_loss_weight', 20.0)
        
        weighted_imf = imf_loss * imf_loss_weight
        combined_loss = weighted_imf + loss_cls
    
        loss_dict = {
            "trajectory": u_pred_pos_physical, 
            "trajectory_loss": combined_loss,
            "imf_loss": imf_loss,
            "loss_cls": loss_cls
        }
        return loss_dict

    def forward_test_imf(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img):
        bs = ego_query.shape[0]
        device = ego_query.device
        
        
    # 1. 准备初始噪声 z1 (t=1)
        #扩展 Anchor 维度以匹配 Batch Size
        anchor_3d = self._get_anchor_3d()
        z0_physical = anchor_3d.unsqueeze(0).repeat(bs, 1, 1, 1)
        
        
        #补齐 Heading 维度，因为 Anchor 只有 x, y
        #zeros_heading = torch.zeros_like(plan_anchor[..., 0:1])
        #plan_anchor_3d = torch.cat([plan_anchor, zeros_heading], dim=-1)
        
        
        # 生成标准化空间下的噪声
        #z1_physical = plan_anchor_3d.clone() # 物理空间的起点 (Anchor)
        #z1_norm = self.norm_odo(z1_physical)
        
    # 2. 准备时间 t=1 和 r=0
        t = torch.zeros((bs,), device=device) # 当前时间 t=0
        r = torch.ones((bs,), device=device)  # 参考时间 r=1 (目标时间) 
        other_inputs = (ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img)
        
    # 3. 网络预测 u和分类分数cls
        u_pred_physical, cls_pred = self.predict_u(z0_physical, t, r, *other_inputs)
        
        #u_pred_physical = self.denorm_odo(u_pred_norm)
        best_traj_physical = u_pred_physical
        
    # 4. 反解 x_pred
        #x_pred_full = z1_physical + u_pred_physical
        #best_traj = x_pred_full

    # 5. 选择概率最高的 Mode
        mode_idx = cls_pred.argmax(dim=-1)
        mode_idx = mode_idx[..., None, None, None].repeat(1, 1, self._num_poses, 3)
        
    # 6. 从 20 条预测轨迹中，选出那条 Best Trajectory
        best_reg = torch.gather(best_traj_physical, 1, mode_idx).squeeze(1)
        
        return {"trajectory": best_reg}

    # --- Legacy Methods (Original DDIM) ---
    def forward_train_legacy(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, targets=None, global_img=None):
        bs = ego_query.shape[0]
        device = ego_query.device
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs, 1, 1, 1)
        odo_info_fut = self.norm_odo(plan_anchor)
        timesteps = torch.randint(0, 50, (bs,), device=device)
        noise = torch.randn(odo_info_fut.shape, device=device)
        noisy_traj_points = self.diffusion_scheduler.add_noise(original_samples=odo_info_fut, noise=noise, timesteps=timesteps).float()
        noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
        noisy_traj_points = self.denorm_odo(noisy_traj_points)

        ego_fut_mode = noisy_traj_points.shape[1]
        traj_pos_embed = gen_sineembed_for_position(noisy_traj_points, hidden_dim=64).flatten(-2)
        traj_feature = self.plan_anchor_encoder(traj_pos_embed).view(bs, ego_fut_mode, -1)
        
        t_emb = self.sinusoidal_emb(timesteps)
        time_embed = self.time_mlp(t_emb).view(bs, 1, -1)

        poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding, global_img)

        trajectory_loss_dict = {}
        ret_traj_loss = 0
        for idx, (poses_reg, poses_cls) in enumerate(zip(poses_reg_list, poses_cls_list)):
            trajectory_loss = self.loss_computer(poses_reg, poses_cls, targets, plan_anchor)
            trajectory_loss_dict[f"trajectory_loss_{idx}"] = trajectory_loss
            ret_traj_loss += trajectory_loss

        mode_idx = poses_cls_list[-1].argmax(dim=-1)
        mode_idx = mode_idx[..., None, None, None].repeat(1, 1, self._num_poses, 3)
        best_reg = torch.gather(poses_reg_list[-1], 1, mode_idx).squeeze(1)
        return {"trajectory": best_reg, "trajectory_loss": ret_traj_loss, "trajectory_loss_dict": trajectory_loss_dict}

    def forward_test_legacy(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, global_img):
        step_num = 2
        bs = ego_query.shape[0]
        device = ego_query.device
        self.diffusion_scheduler.set_timesteps(1000, device)
        step_ratio = 20 / step_num
        roll_timesteps = (np.arange(0, step_num) * step_ratio).round()[::-1].copy().astype(np.int64)
        roll_timesteps = torch.from_numpy(roll_timesteps).to(device)

        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs, 1, 1, 1)
        img = self.norm_odo(plan_anchor)
        noise = torch.randn(img.shape, device=device)
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 8
        img = self.diffusion_scheduler.add_noise(original_samples=img, noise=noise, timesteps=trunc_timesteps)
        ego_fut_mode = img.shape[1]
        
        for k in roll_timesteps[:]:
            x_boxes = torch.clamp(img, min=-1, max=1)
            noisy_traj_points = self.denorm_odo(x_boxes)
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points, hidden_dim=64).flatten(-2)
            traj_feature = self.plan_anchor_encoder(traj_pos_embed).view(bs, ego_fut_mode, -1)
            timesteps = k
            if not torch.is_tensor(timesteps):
                timesteps = torch.tensor([timesteps], dtype=torch.long, device=img.device)
            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(img.device)
            timesteps = timesteps.expand(img.shape[0])
            t_emb = self.sinusoidal_emb(timesteps)
            time_embed = self.time_mlp(t_emb).view(bs, 1, -1)
            poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding, global_img)
            poses_reg = poses_reg_list[-1]
            poses_cls = poses_cls_list[-1]
            x_start = poses_reg[..., :2]
            x_start = self.norm_odo(x_start)
            img = self.diffusion_scheduler.step(model_output=x_start, timestep=k, sample=img).prev_sample
            
        mode_idx = poses_cls.argmax(dim=-1)
        mode_idx = mode_idx[..., None, None, None].repeat(1, 1, self._num_poses, 3)
        best_reg = torch.gather(poses_reg, 1, mode_idx).squeeze(1)
        return {"trajectory": best_reg}
