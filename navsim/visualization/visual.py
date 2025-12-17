import os
import torch
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

# 设置后端
matplotlib.use('Agg')

from navsim.common.dataloader import SceneLoader
from navsim.visualization.plots import plot_bev_with_agent
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.common.dataclasses import SensorConfig, SceneFilter
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent

# ================= 配置区域 =================
# 1. Checkpoint 路径
CKPT_PATH = "/home16T/lq/datasets/navsim_workspace/dataset/exp/imf_balance_fix_v2/2025.12.12.22.31.24/lightning_logs/version_0/checkpoints/epoch_99-step_16700.ckpt"

# 2. 数据集路径 (保持你刚才已经跑通的路径)
DATA_ROOT = "/home16T/lq/datasets/navsim_workspace/dataset/navsim_logs/test"
SENSOR_BLOB_PATH = "/home16T/lq/datasets/navsim_workspace/dataset/sensor_blobs/test"

# 3. 输出目录
OUTPUT_DIR = "vis_results_debug_overfit9"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 4. 可视化数量
NUM_SCENES = 10 
# ===========================================

def main():
    print(f"Loading model from {CKPT_PATH}...")
    
    try:
        cfg = TransfuserConfig()
        cfg.use_imf = True
        
        agent = TransfuserAgent(cfg, lr=1e-4)
        print("Loading checkpoint...")
        model = AgentLightningModule.load_from_checkpoint(CKPT_PATH, agent=agent, strict=False)
        agent = model.agent
        print("Model loaded successfully!")
        
    except Exception as e:
        print(f"Loading failed: {e}")
        import traceback
        traceback.print_exc()
        return

    agent.eval()
    # [关键修改] 既然输入数据在 CPU，我们让模型也在 CPU 跑，避免设备不匹配
    # agent.cuda()  <-- 注释掉了
    agent = agent.cpu() 
    
    print("Loading validation scenes...")
    
    my_sensor_config = SensorConfig.build_all_sensors()
    my_scene_filter = SceneFilter()

    scene_loader = SceneLoader(
        sensor_blobs_path=Path(SENSOR_BLOB_PATH),
        data_path=Path(DATA_ROOT),
        scene_filter=my_scene_filter,
        sensor_config=my_sensor_config
    )
    
    print(f"Total scenes loaded: {len(scene_loader.tokens)}")
    tokens = scene_loader.tokens[:NUM_SCENES]
    
    print(f"Visualizing first {len(tokens)} scenes...")
    
    for i, token in enumerate(tqdm(tokens)):
        try:
            scene = scene_loader.get_scene_from_token(token)
            
            # 绘图
            fig, ax = plot_bev_with_agent(scene, agent)
            # 标注一下这是在 CPU 上跑的
            ax.set_title(f"Scene: {token}\nGreen: GT, Orange: Pred", fontsize=8)
            
            save_path = os.path.join(OUTPUT_DIR, f"vis_{i:03d}_{token}.png")
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            print(f"Failed to visualize token {token}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\nDone! Results saved in {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()