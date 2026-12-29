import json

file_path = "output_tougu_1216.json"

# 1. 读取原始行文本
with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# 2. 解析 JSON 数据
with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 3. 利用缩进，找到每个“顶层用户对象”的起始行号
object_start_lines = []  # 第 i 个用户对应的起始行号 = object_start_lines[i]

for lineno, line in enumerate(lines, start=1):
    # 顶层用户：一般长这样：`    {`
    # 注意这里是“恰好 4 个空格 + {”，避免匹配到 8 个空格、12 个空格的嵌套对象
    if line.startswith("    {") and not line.startswith("        {"):
        object_start_lines.append(lineno)

print(f"顶层对象数 = {len(object_start_lines)}，data 长度 = {len(data)}")

if len(object_start_lines) != len(data):
    print("⚠ 顶层对象数量和 data 长度不一致，说明文件缩进风格和预期不同。")

# 4. 检查 model_json 是否为空，并显示真实行号
for idx, item in enumerate(data):
    user_id = item.get("user_id", "UNKNOWN")
    model_json = item.get("model_json", {})

    if not model_json:
        # 防御一下，避免越界
        if idx < len(object_start_lines):
            line_no = object_start_lines[idx]
        else:
            line_no = "未知"
        print(f"⚠ idx={idx} | 文件第 {line_no} 行 | 用户 {user_id} 的 model_json 为空！")
