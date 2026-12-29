"""
营销数据分析多智能体 Agent - 主入口
交互式对话；可选 -v / --verbose 开启详细日志
"""
import asyncio
import sys
import time
from pathlib import Path
from loguru import logger

# 添加项目根目录
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from swarm import process_with_swarm


def setup_logger(verbose: bool = False):
    """配置日志"""
    logger.remove()
    if verbose:
        logger.add(
            sys.stderr,
            format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
            level="DEBUG"
        )
    else:
        logger.add(
            sys.stderr,
            format="<level>{level: <8}</level> | <level>{message}</level>",
            level="INFO"
        )


async def interactive_mode():
    """交互式对话模式"""
    print("\n" + "=" * 60)
    print(" " * 15 + "Marketing Data Analysis Agent")
    print(" " * 12 + "Multi-Agent Intelligence System")
    print("=" * 60 + "\n")

    print("使用说明：")
    print("  - 输入数据分析需求（如'查一下上月DAU'、'分析用户留存'）")
    print("  - 系统自动判断使用单 Agent 或多 Agent 协作")
    print("  - 输入 'exit' 或 'quit' 退出")
    print("  - 输入 'clear' 清屏")
    print("  - 输入 'help' 查看帮助")
    print("\n" + "-" * 60 + "\n")

    conversation_count = 0

    import uuid
    from datetime import datetime
    session_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"
    logger.info(f"Interactive session started with session_id: {session_id}")

    while True:
        try:
            user_input = input(">>> 您的问题：").strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n感谢使用，再见！\n")
                break

            if user_input.lower() == 'clear':
                print("\033[2J\033[H")
                continue

            if user_input.lower() == 'help':
                print("\n帮助信息：")
                print("  exit/quit - 退出程序")
                print("  clear     - 清屏")
                print("  help      - 显示帮助")
                print("  其他输入  - 作为分析问题处理\n")
                continue

            conversation_count += 1
            print(f"\n[系统] 正在分析... (第 {conversation_count} 次咨询)\n")

            start_time = time.time()
            result = await process_with_swarm(user_input, session_id=session_id)
            end_time = time.time()
            execution_time = end_time - start_time

            if result.get('swarm_enabled'):
                agents_count = len(result.get('agents_involved', []))
                timeout_occurred = result.get('timeout_occurred', False)

                if timeout_occurred and agents_count == 0:
                    print(f"[!] 群体智能模式：系统超时，所有Agent未完成")
                elif timeout_occurred:
                    print(f"[*] 群体智能模式：{agents_count} 个Agent完成（部分超时）")
                else:
                    print(f"[*] 群体智能模式：{agents_count} 个Agent协作")
            else:
                print("[*] 单Agent模式")

            print(f"[时间] 执行耗时：{execution_time:.2f} 秒")

            print("\n[结果]")
            print("-" * 60)
            print(result['answer'])
            print("-" * 60)

            if result.get('suggestions'):
                print(f"\n[行动建议] ({len(result['suggestions'])}条)：")
                for i, suggestion in enumerate(result['suggestions'], 1):
                    print(f"  {i}. {suggestion}")

            print(f"\n{result['disclaimer']}")
            print("\n" + "=" * 60 + "\n")

        except KeyboardInterrupt:
            print("\n\n检测到中断信号，退出...\n")
            break
        except Exception as e:
            logger.error(f"处理请求出错: {e}")
            print(f"\n[!] 处理问题时出错：{e}\n")


def main():
    """主函数"""
    verbose = '-v' in sys.argv or '--verbose' in sys.argv
    setup_logger(verbose)

    try:
        asyncio.run(interactive_mode())
    except Exception as e:
        logger.error(f"程序运行出错: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
