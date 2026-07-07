import acl
import os
from tools.acl.inference import YoloAclNew


model_path = "/root/TADLib/weights/yolo11m_310P3_v2.om"
test_img = "frame_4.jpg"

if not os.path.exists(model_path):
    print(f"model {model_path} not exists")

# 指定设备
device_id = 0
ret = acl.rt.set_device(device_id)
if ret != 0:
    print("set device failed", ret)


    
# 加载模型
yolo = YoloAclNew(model_path, context)


