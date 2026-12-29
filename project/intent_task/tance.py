
from bos_manager import BosManager
import time

AK = "REDACTED"
SK = "REDACTED"
HOST = "bj.bcebos.com"
BUCKET = "acg-algo"
PREFIX = ""  # 没有就留空

bos = BosManager(AK, SK, HOST, BUCKET, PREFIX)

# 1) 读探测：换成一个你确定存在的 key
code, msg, _ = bos.get_data("user/tangxin/tmp/dingtang_0302.json")
print("READ:", code, msg)

# 2) 写探测：临时写一个小文件
obj = f"tmp/aksk_probe_{int(time.time())}.json"
code, msg = bos.put_data(obj, {"ok": True})
print("WRITE:", code, msg)
print("URL:", bos.get_url(obj))

