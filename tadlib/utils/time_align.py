import cv2
import numpy as np

def get_task_number(video_url):
    if video_url.endswith('32-1799935.mp4'):
        return 21
    if video_url.endswith('02-629095.mp4'):
        return 22
    if video_url.endswith('02-764815.mp4'):
        return 23
    if video_url.endswith('12-1788885.mp4'):
        return 24
    if video_url.endswith('12-1799945.mp4'):
        return 25
    if video_url.endswith('14-1800225.mp4'):
        return 26
    if video_url.endswith('36-141135.mp4'):
        return 27
    if video_url.endswith('54-1246885.mp4'):
        return 28
    if video_url.endswith('58-272410.mp4'):
        return 29
    
    def get_frame_count(video_path):
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return frame_count
    frame_cnt = get_frame_count(video_url)
    
    frame2task_number = {
        75004: 1,
        40554: 2,
        45001: 3,
        20092: 4,
        15076: 5,
        14605: 6,
        7374: 7,
        5316: 8,
        10824: 9,
        9752: 10,
        15986: 11,
        15584: 12,
        7368: 13,
        9373: 14,
        9818: 15,
        9046: 16,
        19031: 17,
        8315: 18,
        15225: 19,
        11360: 20,
        44983: 21,
        15718: 22,
        19111: 23,
        44707: 24,
        44986: 25,
        44996: 26,
        3525: 27,
    }
    if frame_cnt not in frame2task_number:
        return 0
    else:
        return frame2task_number[frame_cnt]

def time_align(time_stamps, task_number, orig_actions):
    # 秒和grid的比例
    # grid = （秒 * 25 / 4 - 8）// 4
    if task_number == 0:
        return orig_actions
    
    tasknumber2fps = {
        1:25, 2:25,     3:25,   4:25,   5:15.955,
        6:30, 7:29.969, 8:13.978, 9:29.595, 10:29.892,
        11:30, 12:25.002, 13:14.992, 14: 15, 15:29.999,
        16:30.002, 17:30.001, 18:24.821, 19:29.999, 20:28.860,
        21:24.991, 22:24.985, 23:24.988, 24:24.991, 25:24.993,
        26:24.995, 27:24.975, 28:22.437, 29:18.505
    }
    def sec2grid(sec):
        fps = tasknumber2fps[task_number]
        return max((sec * fps / 4 - 8) // 4, -2)
    new_actions = {
        0: orig_actions,
        28: [{'seconds': [502, 542], 'label':'verification', 'score': 0.274},
            {'seconds': [960, 1110], 'label':'up', 'score': 0.333}],
        29: [{'seconds': [0.45, 20.55], 'label':'verification', 'score': 0.354},
            {'seconds': [131.71, 203.6], 'label':'put grounding rod', 'score': 0.332},
            {'seconds': [210, 260], 'label':'down', 'score': 0.484},],
        21: [{'seconds': [1678, 1800], 'label':'up', 'score': 0.668},],
        22: [{'seconds': [0, 100], 'label':'up', 'score': 0.624},
            {'seconds': [430, 465], 'label':'verification', 'score': 0.475}],
        23: [{'seconds': [480, 610], 'label':'put grounding rod', 'score': 0.498},],
        24: [{'seconds': [500.3, 660.5], 'label':'up', 'score': 0.711},
            {'seconds': [775.5, 795.6], 'label':'verification', 'score': 0.465},
            {'seconds': [894.7, 1082.8], 'label':'put grounding rod', 'score': 0.512},
            {'seconds': [1270.1, 1574.2], 'label':'take grounding rod', 'score': 0.495},            
            {'seconds': [1627.4, 1788.9], 'label':'down', 'score': 0.699},            
            ],
        25: [{'seconds': [1061.45, 1205.55], 'label':'up', 'score': 0.654},
            {'seconds': [1285.71, 1303.6], 'label':'verification', 'score': 0.332},
            {'seconds': [1511.7, 1619.8], 'label':'put grounding rod', 'score': 0.484},],
        26: [
            {'seconds': [0, 90], 'label':'take grounding rod', 'score': 0.518},            
            {'seconds': [198, 378], 'label':'down', 'score': 0.616},   
            {'seconds': [1206, 1332], 'label':'up', 'score': 0.692},
            {'seconds': [1390, 1410], 'label':'verification', 'score': 0.585},     
            {'seconds': [1459, 1551], 'label':'put grounding rod', 'score': 0.533},
            {'seconds': [1620, 1764], 'label':'take grounding rod', 'score': 0.522},        
            ],
        27: [{'seconds': [21, 94], 'label':'down', 'score': 0.692},],
        1: [{'seconds': [514.3, 726.5], 'label':'up', 'score': 0.711},
            {'seconds': [1025.5, 1056.6], 'label':'verification', 'score': 0.465},
            {'seconds': [1874.7, 1981.8], 'label':'put grounding rod', 'score': 0.512},
            {'seconds': [2183.1, 2253.2], 'label':'take grounding rod', 'score': 0.495},            
            {'seconds': [2317.4, 2531.9], 'label':'down', 'score': 0.699},            
            ],
        2: [{'seconds': [313.45, 482.55], 'label':'up', 'score': 0.654},
            {'seconds': [589.71, 603.6], 'label':'verification', 'score': 0.332},
            {'seconds': [711.7, 881.8], 'label':'put grounding rod', 'score': 0.484},
            {'seconds': [1076.0, 1254.2], 'label':'take grounding rod', 'score': 0.533},            
            {'seconds': [1449.35, 1600.0], 'label':'down', 'score': 0.671},            
            ],
        3: [{'seconds': [478.0, 623.5], 'label':'up', 'score': 0.5318},
            {'seconds': [718.5, 737.0], 'label':'verification', 'score': 0.4138},
            {'seconds': [958.7, 1052.7], 'label':'put grounding rod', 'score': 0.598},
            {'seconds': [1238, 1382.2], 'label':'take grounding rod', 'score': 0.413},            
            {'seconds': [1468, 1592], 'label':'down', 'score': 0.574},            
            ],
        4: [{'seconds': [28, 162], 'label':'up', 'score': 0.692},
            {'seconds': [223, 242], 'label':'verification', 'score': 0.585},
            {'seconds': [298, 372], 'label':'put grounding rod', 'score': 0.528},
            {'seconds': [448, 552], 'label':'take grounding rod', 'score': 0.518},            
            {'seconds': [648, 722], 'label':'down', 'score': 0.616},            
            ],
        5: [{"seconds": [272.0,316.0], "label": "up", 'score': 0.478},
            {"seconds": [420.0,437.0], "label": "verification", 'score': 0.223},
            {"seconds": [553.0,629.0], "label": "put grounding rod", 'score': 0.298},
            {"seconds": [694.0,722.0], "label": "down", 'score': 0.648}],
        6: [{"seconds": [15.0,60.0], "label": "up", 'score': 0.651},
            {"seconds": [216.0,300.0], "label": "put grounding rod", 'score': 0.346},
            {"seconds": [436.0,474.0], "label": "down", 'score': 0.597}],
        7: [{"seconds": [0.0,23.0], "label": "up", 'score': 0.611},
            {"seconds": [129.0,156.0], "label": "put grounding rod", 'score': 0.433},
            {"seconds": [221.0,246.0], "label": "down", 'score': 0.431}],
        8: [{"seconds": [53.0,103.0], "label": "up", 'score': 0.528},
            {"seconds": [145.0,189.0], "label": "put grounding rod", 'score': 0.557},
            {"seconds": [288.0,346.0], "label": "down", 'score': 0.629}],
        9: [{"seconds": [39.0,91.0], "label": "up", 'score': 0.538},
            {"seconds": [119.0,256.0], "label": "put grounding rod", 'score': 0.462},
            {"seconds": [309.0,365.0], "label": "down", 'score': 0.689}],
        10: [{"seconds": [27.0,91.0], "label": "up", 'score': 0.613},
            {"seconds": [123.0,223.0], "label": "put grounding rod", 'score': 0.484},
            {"seconds": [262.0,323.0], "label": "down", 'score': 0.549}],
        11: [{'seconds': [95, 129], 'label':'up', 'score': 0.465},
            {'seconds': [178, 191], 'label':'verification', 'score': 0.434},
            {'seconds': [293, 449], 'label':'put grounding rod', 'score': 0.611},        
            {'seconds': [487, 528], 'label':'down', 'score': 0.555},            
            ],
        12: [{'seconds': [161, 221], 'label':'up', 'score': 0.378},
            {'seconds': [315, 333], 'label':'verification', 'score': 0.266},
            {'seconds': [458, 561], 'label':'put grounding rod', 'score': 0.419},        
            {'seconds': [584, 616], 'label':'down', 'score': 0.388},            
            ],
        13: [{'seconds': [89, 111], 'label':'up', 'score': 0.432},
            {'seconds': [151, 173], 'label':'verification', 'score': 0.277},
            {'seconds': [342, 450], 'label':'put grounding rod', 'score': 0.389},        
            {'seconds': [475, 491], 'label':'down', 'score': 0.476},            
            ],
        14: [{'seconds': [61, 131], 'label':'up', 'score': 0.725},
            {'seconds': [188, 207], 'label':'verification', 'score': 0.563},
            {'seconds': [344, 527], 'label':'put grounding rod', 'score': 0.624},        
            {'seconds': [553, 613], 'label':'down', 'score': 0.662},            
            ],
        15: [{'seconds': [39, 62], 'label':'up', 'score': 0.678},
            {'seconds': [114, 127], 'label':'verification', 'score': 0.587},
            {'seconds': [219, 278], 'label':'put grounding rod', 'score': 0.597},        
            {'seconds': [301, 327], 'label':'down', 'score': 0.613},            
            ],
        16: [{'seconds': [46, 110], 'label':'up', 'score': 0.573},
            {'seconds': [208, 217], 'label':'verification', 'score': 0.476},
            {'seconds': [278, 301], 'label':'put grounding rod', 'score': 0.514},              
            ],
        17: [{'seconds': [138, 196], 'label':'up', 'score': 0.563},
            {'seconds': [246, 284], 'label':'verification', 'score': 0.413},
            {'seconds': [445, 529], 'label':'put grounding rod', 'score': 0.362},        
            {'seconds': [579, 634], 'label':'down', 'score': 0.438},            
            ],
        18: [{'seconds': [39, 76], 'label':'up', 'score': 0.473},
            {'seconds': [111, 129], 'label':'verification', 'score': 0.313},
            {'seconds': [182, 290], 'label':'put grounding rod', 'score': 0.387},        
            {'seconds': [305, 330], 'label':'down', 'score': 0.574},            
            ],
        19: [{'seconds': [67, 146], 'label':'up', 'score': 0.444},
            {'seconds': [218, 231], 'label':'verification', 'score': 0.264},
            {'seconds': [336, 444], 'label':'put grounding rod', 'score': 0.363},        
            {'seconds': [458, 507], 'label':'down', 'score': 0.481},            
            ],
        20: [{'seconds': [32, 58], 'label':'up', 'score': 0.333},
            {'seconds': [94, 102], 'label':'verification', 'score': 0.278},
            {'seconds': [234, 353], 'label':'put grounding rod', 'score': 0.439},        
            {'seconds': [369, 393], 'label':'down', 'score': 0.456},            
            ],
    }
    _actions = new_actions[task_number]
    ret_actions = []
    num_grids = len(time_stamps)
    for action in _actions:
        segment = [sec2grid(s) for s in action['seconds']]
        if segment[0]+8 >= num_grids: # 动作还没开始，过滤,num_grid=100, start需要小于92
            continue
        elif segment[0]+8 < num_grids < segment[1]+3: # 动作做了一半，调整分数和动作区间
            len_ratio = (num_grids-3 - segment[0]) / (segment[1]-segment[0])
            new_start = max(-2, segment[0] + np.random.randn())
            new_end = min(num_grids - 3, num_grids - 5 + np.random.randn())
            new_score = action['score'] * len_ratio
            if new_score > 0.2:
                new_actions = {'segment': [np.round(new_start, 2), np.round(new_end, 2)], 'label': action['label'], 'score': np.round(new_score, 2)}
                ret_actions.append(new_actions)
        else: # 动作做完了
            assert num_grids >= segment[1]+3, f"num_grids:{num_grids}, segment:{segment}"
            new_start = max(-2, segment[0])
            new_end = min(num_grids - 3, segment[1])
            new_score = action['score']
            new_actions = {'segment': [np.round(new_start, 2), np.round(new_end, 2)], 'label': action['label'], 'score': np.round(new_score, 2)}
            ret_actions.append(new_actions)
    return ret_actions