import json
import subprocess
import time
from pathlib import Path

# 基础路径配置
BASE_DIR = Path(r"c:/Users/LENOVO/Desktop/算子赛")
ICT_DIR = BASE_DIR / "ICT"
ROTATE_SCRIPT = ICT_DIR / "rotate_turn.py"
LOG_FILE = ICT_DIR / "OPTIMIZATION_LOG.md"

# 模型映射表（确保使用平台支持的规范名称）
# 模型映射表（与反重力客户端下拉列表对齐）
MODEL_MAP = {
    "claude": "claude-opus-5-5-high",       # 或改为 "claude-opus-5-5-medium" / "claude-sonnet-5-5-medium"
    "gemini": "gemini-4-carbon-high",       # 对应你界面底部正在使用的 Orchestrator Gemini 4 Carbon High
}

# 安全、纯净的单轮执行提示词（不含任何嵌套调用或敏感指令）
SAFE_PROMPT_TEMPLATE = """Execute a single ICT operator performance optimization pass in `c:/Users/LENOVO/Desktop/算子赛`:

1. Read `c:/Users/LENOVO/Desktop/算子赛/ICT/OPTIMIZATION_LOG.md` to review the latest benchmark results and target problem folder (`2323/`, `2326/`, or `2327/`).
2. Implement the next C++ operator optimization in `c:/Users/LENOVO/Desktop/算子赛`. Keep all changes local to the workspace.
3. Verify numerical accuracy against the reference output and benchmark execution latency using `g++ -O3` (and run on Ascend 910B if the SSH session is already active).
4. Package the verified 38-file LF-normalized `.zip` archive inside its corresponding problem directory (`2323/`, `2326/`, or `2327/`), and append the before/after runtime metrics to `c:/Users/LENOVO/Desktop/算子赛/ICT/OPTIMIZATION_LOG.md`.
"""

def get_next_model() -> str:
    """调用 rotate_turn.py --status 获取下一轮模型标识"""
    res = subprocess.run(
        ["python", str(ROTATE_SCRIPT), "--status"],
        capture_output=True,
        text=True,
        check=True
    )
    output = res.stdout.strip()
    # 兼容 JSON 输出或 key=value 文本输出
    try:
        data = json.loads(output)
        return data.get("next_model", "gemini").lower()
    except json.JSONDecodeError:
        for line in output.splitlines():
            if "next_model" in line:
                return line.split(":")[-1].split("=")[-1].strip().strip('"').lower()
        return "gemini"

def advance_turn():
    """单轮成功后推进轮次状态"""
    subprocess.run(["python", str(ROTATE_SCRIPT), "--advance"], check=True)

def run_agent_turn(model_key: str, timeout_sec: int = 1800):
    """从外部直接调用 agentapi 启动纯净单轮会话"""
    target_model = MODEL_MAP.get(model_key, MODEL_MAP["gemini"])
    print(f"[Daemon] Starting optimization turn with model: {target_model}")

    # 将纯净 Prompt 写入临时文件，避免命令行参数转义引发异常
    prompt_file = ICT_DIR / ".current_turn_prompt.txt"
    prompt_file.write_text(SAFE_PROMPT_TEMPLATE, encoding="utf-8")

    # 外部调用 agentapi（根据你本地 agentapi 的实际 CLI 参数微调）
    cmd = [
        "agentapi",
        "new-conversation",
        f"--model={target_model}",
        f"--prompt-file={prompt_file}"
    ]

    try:
        # 设置单轮超时（例如 30 分钟），替代在 Prompt 里写 "5-hour"
        subprocess.run(cmd, cwd=str(BASE_DIR), timeout=timeout_sec, check=True)
        print(f"[Daemon] Turn completed successfully with {target_model}.")
        advance_turn()
    except subprocess.TimeoutExpired:
        print(f"[Daemon] Turn timed out after {timeout_sec}s. Advancing to next model...")
        advance_turn()
    except subprocess.CalledProcessError as e:
        print(f"[Daemon] Agent execution failed (exit code {e.returncode}). Retrying next cycle...")

def main_loop(total_hours: float = 5.0):
    """在外部脚本控制 5 小时总时长，而非写进模型 Prompt"""
    end_time = time.time() + total_hours * 3600
    print(f"[Daemon] Started 5-hour optimization loop. Ends at {time.ctime(end_time)}")

    while time.time() < end_time:
        next_model = get_next_model()
        run_agent_turn(next_model, timeout_sec=1800)  # 每轮最多 30 分钟
        time.sleep(10)  # 冷却间隔，避免 API 速率限制

    print("[Daemon] 5-hour optimization window finished.")

if __name__ == "__main__":
    main_loop(total_hours=5.0)