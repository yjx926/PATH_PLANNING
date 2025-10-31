import argparse
import glob
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd


def find_latest_csv(log_dir: str) -> str:
    files = glob.glob(os.path.join(log_dir, "*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {log_dir}")
    # 按修改时间排序，取最新
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0]


def load_log(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # 兼容不同标题：去除列名两侧空格
    df.columns = [c.strip() for c in df.columns]
    # 标准化需要的列名
    # Episode 列可能为 sum_Episode 或 Episode，优先使用 Episode
    if "Episode" not in df.columns and "sum_Episode" in df.columns:
        df.rename(columns={"sum_Episode": "Episode"}, inplace=True)
    # 奖励/分数列
    if "Avg.Score" in df.columns:
        reward_col = "Avg.Score"
    elif "Score" in df.columns:
        reward_col = "Score"
    else:
        # 兜底：找包含 score 的列
        cand = [c for c in df.columns if "score" in c.lower()]
        if not cand:
            raise KeyError("No score/Avg.Score column found in CSV")
        reward_col = cand[0]
    # loss 列
    if "loss" in df.columns:
        loss_col = "loss"
    else:
        cand = [c for c in df.columns if "loss" in c.lower()]
        loss_col = cand[0] if cand else None

    return df, reward_col, loss_col


def moving_average(x, k=10):
    if k <= 1:
        return x
    s = pd.Series(x)
    return s.rolling(window=k, min_periods=1).mean().values


def plot_curves(df: pd.DataFrame, episode_col: str, reward_col: str, loss_col: str, out_dir: str, smooth_k: int):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%m%d_%H%M%S")

    # 处理横轴
    if episode_col in df.columns:
        x = df[episode_col].values
    else:
        x = list(range(1, len(df) + 1))

    # 奖励曲线
    rewards = df[reward_col].values
    rewards_smooth = moving_average(rewards, smooth_k)
    plt.figure(figsize=(10, 5))
    plt.plot(x, rewards, alpha=0.35, label=f"{reward_col}")
    plt.plot(x, rewards_smooth, color="tab:blue", label=f"{reward_col} (MA{smooth_k})")
    plt.xlabel("Episode")
    plt.ylabel("Reward/Score")
    plt.title("Reward Curve")
    plt.legend()
    reward_png = os.path.join(out_dir, f"reward_curve_{ts}.png")
    plt.tight_layout()
    plt.savefig(reward_png, dpi=150)
    plt.close()

    # Loss 曲线
    if loss_col is not None and loss_col in df.columns:
        losses = df[loss_col].values
        losses_smooth = moving_average(losses, smooth_k)
        plt.figure(figsize=(10, 5))
        plt.plot(x, losses, alpha=0.35, color="tab:orange", label=f"{loss_col}")
        plt.plot(x, losses_smooth, color="tab:red", label=f"{loss_col} (MA{smooth_k})")
        plt.xlabel("Episode")
        plt.ylabel("Loss")
        plt.title("Loss Curve")
        plt.legend()
        loss_png = os.path.join(out_dir, f"loss_curve_{ts}.png")
        plt.tight_layout()
        plt.savefig(loss_png, dpi=150)
        plt.close()
    else:
        loss_png = None

    return reward_png, loss_png


def main():
    parser = argparse.ArgumentParser(description="Plot reward and loss curves from training logs")
    parser.add_argument("--csv", type=str, default=None, help="Path to a specific CSV log file. If not provided, use latest in ./logs")
    parser.add_argument("--log_dir", type=str, default="./logs", help="Directory of logs")
    parser.add_argument("--out_dir", type=str, default="./logs", help="Directory to save figures")
    parser.add_argument("--smooth", type=int, default=10, help="Moving average window size")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv(args.log_dir)
    df, reward_col, loss_col = load_log(csv_path)

    # 选择合理的 episode 列
    episode_col = "Episode" if "Episode" in df.columns else ("sum_Episode" if "sum_Episode" in df.columns else None)
    reward_png, loss_png = plot_curves(df, episode_col, reward_col, loss_col, args.out_dir, args.smooth)

    print(f"Saved reward curve to: {reward_png}")
    if loss_png:
        print(f"Saved loss curve to: {loss_png}")
    else:
        print("No loss column found; loss curve not generated.")


if __name__ == "__main__":
    main()


