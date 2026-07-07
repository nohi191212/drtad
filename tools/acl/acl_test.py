import acl
import os

model_path = "/root/TADLib/weigts/videomae_v2_b_310P3_v1.om"
if not os.path.exists(model_path):
    print(f"model {model_path} not exists")

# 指定设备
device_id = 0
ret = acl.rt.set_device(device_id)
if ret != 0:
    print("set device failed", ret)

# 在设备创建上下文
context, ret = acl.rt.create_context(device_id)
if ret != 0:
    print("create context failed", ret)
    
# 加载模型
model_id, ret = acl.mdl.load_from_file(model_path)
if ret != 0:
    print("load model failed", ret)

