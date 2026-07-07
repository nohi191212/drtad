import os
import inspect

def builder_error_message(func):
    def wrapper(cfg, **kwargs):
        try:
            return func(cfg, **kwargs)
        except Exception as e:
            print(f"Error occurred in function '{func.__name__}'. cfg['type'] is: {cfg.get('type')}")
            print(f"Error details: {e}")
            print(f"Module {cfg.get('type')} is defined in {cls_to_path[cfg.get('type')]}.")
            quit()
    return wrapper

# class to file path mapping
cls_to_path = {}

evaluators = {}
def register_evaluator(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        evaluators[name] = cls
        return cls
    return decorator


@builder_error_message
def build_evaluator(evaluator_cfg):
    name = evaluator_cfg['type']
    evaluator_cfg.pop('type')
    return evaluators[name](**evaluator_cfg)


def remove_duplicate_annotations(ants, tol=1e-3):
    # remove duplicate annotations (same category and starting/ending time)
    valid_events = []
    for event in ants:
        s, e, l = event["segment"][0], event["segment"][1], event["label"]
        # here, we add removing the events whose duration is 0, (HACS)
        if e - s <= 0:
            continue
        valid = True
        for p_event in valid_events:
            if (
                (abs(s - p_event["segment"][0]) <= tol)
                and (abs(e - p_event["segment"][1]) <= tol)
                and (l == p_event["label"])
            ):
                valid = False
                break
        if valid:
            valid_events.append(event)
    return valid_events
