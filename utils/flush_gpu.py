import torch
import gc

def flush_gpu():
    globals_to_clear = ['model', 'trainer', 'inputs', 'outputs', 'optimizer']
    for var in globals_to_clear:
        if var in globals():
            del globals()[var]
            
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Allocated VRAM: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    print(f"Cached VRAM: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")