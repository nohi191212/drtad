import acl
import numpy as np
np.set_printoptions(precision=2, suppress=True)
import cv2 
import time

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
 
class AclInference:
    def __init__(self, model_path, context, device_id=0, model_type=""):
        self.device_id = device_id
        self.context = context

        # 从om离线模型文件中加载模型
        self.model_id, ret = acl.mdl.load_from_file(model_path)
        if ret == 0:
            print(f"模型 {self.model_id} ({model_type}) 加载成功")
        else:
            print(f"模型 {self.model_id} ({model_type}) 加载失败, 返回值 {ret}")
            quit()
        
        # 创建空白模型描述信息，获取模型描述信息的指针地址 
        self.model_desc = acl.mdl.create_desc()
        # print(f"模型 {self.model_id} 的描述信息指针为 {self.model_desc}") 
        # 通过模型的ID，将模型的描述信息填充到model_desc 
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        if ret == 0:
            pass
            # print(f"模型 {self.model_id} 描述信息获取成功")
        
        # 创建输入数据集 
        self.input_dataset, self.input_data = self.prepare_dataset('input') 
        # 创建输出数据集 
        self.output_dataset, self.output_data = self.prepare_dataset('output')

 
    def prepare_dataset(self, io_type): 
        # 准备数据集 
        if io_type == "input": 
            # 获得模型输入的个数 
            io_num = acl.mdl.get_num_inputs(self.model_desc) 
            acl_mdl_get_size_by_index = acl.mdl.get_input_size_by_index 
        else: 
            # 获得模型输出的个数 
            io_num = acl.mdl.get_num_outputs(self.model_desc) 
            acl_mdl_get_size_by_index = acl.mdl.get_output_size_by_index 
        # 创建aclmdlDataset类型的数据，描述模型推理的输入。 
        dataset = acl.mdl.create_dataset() 
        datas = [] 
        for i in range(io_num): 
            # 获取所需的buffer内存大小 
            buffer_size = acl_mdl_get_size_by_index(self.model_desc, i) 
            # 申请buffer内存 
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_FIRST) 
            # 从内存创建buffer数据 
            data_buffer = acl.create_data_buffer(buffer, buffer_size) 
            # 将buffer数据添加到数据集 
            _, ret = acl.mdl.add_dataset_buffer(dataset, data_buffer) 
            datas.append({"buffer": buffer, "data": data_buffer, "size": buffer_size}) 
        return dataset, datas
 
    def process_output(self):
        inference_result = []
        for i, item in enumerate(self.output_data):
            buffer_host, ret = acl.rt.malloc_host(self.output_data[i]["size"]) 
            # 将推理输出数据从Device传输到Host。 
            ret = acl.rt.memcpy(buffer_host,                    # 目标地址 host 
                                self.output_data[i]["size"],    # 目标地址大小 
                                self.output_data[i]["buffer"],  # 源地址 device 
                                self.output_data[i]["size"],    # 源地址大小 
                                ACL_MEMCPY_DEVICE_TO_HOST)      # 模式：从device到host 
            # 从内存地址获取bytes对象 
            bytes_out = acl.util.ptr_to_bytes(buffer_host, self.output_data[i]["size"]) 
            # 按照float32格式将数据转为numpy数组 
            data = np.frombuffer(bytes_out, dtype=np.float32) 
            inference_result.append(data)
        return inference_result
 
    def load_input_data(self, inputs):
        bytes_data = inputs.tobytes()
        bytes_ptr = acl.util.bytes_to_ptr(bytes_data)
        # 将图片数据从Host传输到Device。
        acl.rt.memcpy(self.input_data[0]["buffer"], 
                      self.input_data[0]["size"], 
                      bytes_ptr,
                      len(bytes_data), ACL_MEMCPY_HOST_TO_DEVICE)
 
    def execute(self):
        acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset)
 
    def __del__(self): 
        # 析构函数 按照初始化资源的相反顺序释放资源。 
        # 销毁输入输出数据集 
        for dataset in [self.input_data, self.output_data]: 
            while dataset: 
                item = dataset.pop() 
                ret = acl.destroy_data_buffer(item["data"])    # 销毁buffer数据 
                ret = acl.rt.free(item["buffer"])              # 释放buffer内存 
        ret = acl.mdl.destroy_dataset(self.input_dataset)      # 销毁输入数据集 
        ret = acl.mdl.destroy_dataset(self.output_dataset)     # 销毁输出数据集 
        # 销毁模型描述 
        ret = acl.mdl.destroy_desc(self.model_desc) 
        # 卸载模型 
        ret = acl.mdl.unload(self.model_id) 





class YoloAcl(AclInference):
    def __init__(self, model_path, context, device_id=0, conf_thresh=0.2, iou_thresh=0.4):
        super().__init__(model_path, context, device_id) 
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.classes = ["human", "rod", "pole"]
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))
        self.color_palette = np.array([[154, 157, 252], [173, 205, 249], [155, 175, 131]], dtype=self.color_palette.dtype)
        
    def preprocessing(self, img):
        if isinstance(img, str):
            img = cv2.imread(img)
        else:
            img = img

        H, W = img.shape[:2]
        self.img_height, self.img_width = H, W
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img, self.ratio, (self.dw, self.dh) = self.letterbox(img, new_shape=(640, 640))
        img = np.array(img) / 255.0
        img = np.transpose(img, (2, 0, 1)) # HWC to CHW
        img = np.expand_dims(img, axis=0).astype(np.float32)
        return img
    
    def letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114)):
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh)), int(round(dh))
        left, right = int(round(dw)), int(round(dw))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, (r, r), (dw, dh)
    
    def postprocessing(self, preds, orig_img=None, return_img=False):
        if orig_img is not None:
            if isinstance(orig_img, str):
                input_image = cv2.imread(orig_img)
            elif isinstance(orig_img, np.ndarray):
                input_image = orig_img
            else:
                raise TypeError("Unsupported type for `orig_img`: {}".format(type(orig_img)))
        
        
        # preds: (1, 4+Ncls, 8400)
        outputs = preds[0].transpose(1, 0) # (8400, 7) # x1 y1 x2 y2 c1 c2 c3
        scores = outputs[:, 4:].max(axis=-1)
        score_mask = scores > self.conf_thresh
        outputs = outputs[score_mask]
        rows = outputs.shape[0]
        boxes, scores, class_ids = [], [], []
        for i in range(rows):
            classes_scores = outputs[i][4:]
            max_score = np.amax(classes_scores)
            if max_score >= self.conf_thresh:
                class_id = np.argmax(classes_scores)
                x, y, w, h = outputs[i][0], outputs[i][1], outputs[i][2], outputs[i][3]
                x -= self.dw
                y -= self.dh
                x /= self.ratio[0]
                y /= self.ratio[1]
                w /= self.ratio[0]
                h /= self.ratio[1]
                left = int(x - w / 2)
                top = int(y - h / 2)
                width = int(w)
                height = int(h)
                boxes.append([left, top, width, height])
                scores.append(max_score)
                class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_thresh, self.iou_thresh)
        
        _boxes = [boxes[i] for i in indices]
        _scores = [scores[i] for i in indices]
        _class_ids = [class_ids[i] for i in indices]
        
        # 从 (x, y, w, h) 转换为 (x1, y1, x2, y2)
        if len(_boxes) > 0:
            _boxes = [np.array(box, dtype=np.int32) for box in _boxes] # 
            np_boxes = np.array(_boxes, dtype=np.int32)
            np_boxes[:, [2, 3]] = np_boxes[:, [0, 1]] + np_boxes[:, [2, 3]]
            np_boxes[:, [0, 2]] = np.clip(np_boxes[:, [0, 2]], 0, self.img_width)
            np_boxes[:, [1, 3]] = np.clip(np_boxes[:, [1, 3]], 0, self.img_height)
            np_scores = np.array(_scores, dtype=np.float32).reshape(-1, 1)
            np_class_ids = np.array(_class_ids, dtype=np.int32).reshape(-1, 1)
            results = np.concatenate((np_boxes, np_scores, np_class_ids), axis=1)
        else:
            results = np.ndarray(shape=(0, 7), dtype=np.float32)
        
        if return_img:
            for i in indices:
                box = boxes[i]
                score = scores[i]
                class_id = class_ids[i]
                self.draw_detections(input_image, box, score, class_id)
            return results, input_image
        else:
            return results
        
        
    def draw_detections(self, img, box, score, class_id):
        x1, y1, w, h = box
        color = self.color_palette[class_id]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color, 2)
        label = f"{self.classes[class_id]}: {score:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_x = x1
        label_y = y1 - 10 if y1 - 10 > label_height else y1 + 10
        cv2.rectangle(img, (label_x, label_y - label_height), (label_x + label_width, label_y + label_height), color, cv2.FILLED)
        cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    
    
    def __call__(self, img, return_img=False):
        # t0 = time.time()
        img_data = self.preprocessing(img)

        # t1 = time.time() #~0.019
        self.load_input_data(img_data)
        self.execute()
        
        # t2 = time.time() #~0.015
        preds = self.process_output()[0]
        preds = np.reshape(preds, (1, 7, 8400))
        
        # t3 = time.time() #~0.0002
        if return_img:
            preds, _img = self.postprocessing(preds, orig_img=img, return_img=return_img) # 0.1
            # print(t1-t0, t2-t1, t3-t2, time.time()-t3)
            return preds, _img
        else:
            preds = self.postprocessing(preds)
            return preds, None



class YoloAclNew(AclInference):
    def __init__(self, model_path, context, device_id=0, conf_thresh=0.2, iou_thresh=0.4, model_type="yolo"):
        super().__init__(model_path, context, device_id, model_type) 
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.classes = ["human", "rod", "pole"]
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))
        self.color_palette = np.array([[154, 157, 252], [173, 205, 249], [155, 175, 131]], dtype=self.color_palette.dtype)
        
    def preprocessing(self, img):
        if isinstance(img, str):
            img = cv2.imread(img)
        else:
            img = img

        H, W = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img, r, (dw, dh) = self.letterbox(img, new_shape=(640, 640))
        img = np.array(img) / 255.0
        img = np.transpose(img, (2, 0, 1)) # HWC to CHW
        img = np.expand_dims(img, axis=0).astype(np.float32)
        return img, H, W, r, dw, dh
    
    def letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114)):
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh)), int(round(dh))
        left, right = int(round(dw)), int(round(dw))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, (r, r), (dw, dh)
    
    def postprocessing(self, H, W, r, dw, dh, preds, orig_img=None, return_img=False):
        
        if orig_img is not None:
            if isinstance(orig_img, str):
                input_image = cv2.imread(orig_img)
            elif isinstance(orig_img, np.ndarray):
                input_image = orig_img
            else:
                raise TypeError("Unsupported type for `orig_img`: {}".format(type(orig_img)))
        
        
        # preds: (1, 4+Ncls, 8400)
        outputs = preds[0].transpose(1, 0) # (8400, 7) # x1 y1 x2 y2 c1 c2 c3
        scores = outputs[:, 4:].max(axis=-1)
        score_mask = scores > self.conf_thresh
        outputs = outputs[score_mask]
        rows = outputs.shape[0]
        boxes, scores, class_ids = [], [], []
        for i in range(rows):
            classes_scores = outputs[i][4:]
            max_score = np.amax(classes_scores)
            if max_score >= self.conf_thresh:
                class_id = np.argmax(classes_scores)

                x, y, w, h = outputs[i][0], outputs[i][1], outputs[i][2], outputs[i][3]
                x -= dw
                y -= dh
                x /= r[0]
                y /= r[1]
                w /= r[0]
                h /= r[1]

                left = int(x - w / 2)
                top = int(y - h / 2)
                width = int(w)
                height = int(h)
                boxes.append([left, top, width, height])
                scores.append(max_score)
                class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_thresh, self.iou_thresh)
        _boxes = [boxes[i] for i in indices]
        _scores = [scores[i] for i in indices]
        _class_ids = [class_ids[i] for i in indices]
        
        # 从 (x, y, w, h) 转换为 (x1, y1, x2, y2)
        if len(_boxes) > 0:
            _boxes = [np.array(box, dtype=np.int32) for box in _boxes] # 
            np_boxes = np.array(_boxes, dtype=np.int32)
            np_boxes[:, [2, 3]] = np_boxes[:, [0, 1]] + np_boxes[:, [2, 3]]
            np_boxes[:, [0, 2]] = np.clip(np_boxes[:, [0, 2]], 0, W)
            np_boxes[:, [1, 3]] = np.clip(np_boxes[:, [1, 3]], 0, H)
            np_scores = np.array(_scores, dtype=np.float32).reshape(-1, 1)
            np_class_ids = np.array(_class_ids, dtype=np.int32).reshape(-1, 1)
            results = np.concatenate((np_boxes, np_scores, np_class_ids), axis=1)
        else:
            results = np.ndarray(shape=(0, 7), dtype=np.float32)
        
        if return_img:
            for i in indices:
                box = boxes[i]
                score = scores[i]
                class_id = class_ids[i]
                self.draw_detections(input_image, box, score, class_id)
            return results, input_image
        else:
            return results
        
        
    def draw_detections(self, img, box, score, class_id):
        x1, y1, w, h = box
        color = self.color_palette[class_id]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color, 2)
        label = f"{self.classes[class_id]}: {score:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_x = x1
        label_y = y1 - 10 if y1 - 10 > label_height else y1 + 10
        cv2.rectangle(img, (label_x, label_y - label_height), (label_x + label_width, label_y + label_height), color, cv2.FILLED)
        cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    
    
    def __call__(self, img, return_img=False):
        # t0 = time.time()
        img_data, H, W, r, dw, dh = self.preprocessing(img)
        # t1 = time.time() #~0.019
        self.load_input_data(img_data)
        self.execute()
        
        # t2 = time.time() #~0.015
        preds = self.process_output()[0]
        preds = np.reshape(preds, (1, 7, 8400))
        
        # t3 = time.time() #~0.0002
        if return_img:
            preds, _img = self.postprocessing(H, W, r, dw, dh, 
                                              preds, orig_img=img, return_img=return_img) # 0.1
            # print(t1-t0, t2-t1, t3-t2, time.time()-t3)
            return preds, _img
        else:
            preds = self.postprocessing(H, W, r, dw, dh,
                                        preds)
            return preds, None

    


class VideoMAEAcl(AclInference):
    def __init__(self, model_path, context, device_id=1):
        super().__init__(model_path, context, device_id) 
        
    def __call__(self, clip):
        self.load_input_data(clip)
        self.execute()
        feats = self.process_output()[0]

        return feats


# YOLO模型测试
if __name__ == "__main__":
    # 模型路径
    model_path = "/root/TADLib/weights/yolo11m_310P3.om"
    # 输入图片路径
    image_path = "/root/TADLib/test_videos/frame_4.jpg"

    acl.init()
    model = YoloAcl(model_path)
    img = cv2.imread(image_path)
    preds, img = model(img, return_img=True)
    cv2.imwrite("result.jpg", img)
    # preds = model(img)
    print(preds)


# # VideoMAE模型测试
# if __name__ == "__main__":
#     # 模型路径
#     model_path = "/root/autodl-tmp/TADLib-code/weights/videomae_v2_b_910B2.om"
    
#     input_data = np.random.rand(1, 3, 16, 224, 224)
#     model = VideoMAEAcl(model_path)
#     feat = model(input_data)

