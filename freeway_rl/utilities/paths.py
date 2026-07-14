import sys
from pathlib import Path

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# Determine path constants based on file location
# Path of this file: <PROJECT_ROOT>/freeway_rl/utilities/paths.py
FILE_DIR = Path(__file__).resolve().parent
FREEWAY_RL_DIR = FILE_DIR.parent
PROJECT_ROOT = FREEWAY_RL_DIR.parent

def resolve_model_path(model_path_str: str) -> Path:
    """
    Resolve the absolute path of a model file across multiple candidate directories.
    
    Args:
        model_path_str: Path to model provided by the user.
        
    Returns:
        The resolved Path object.
        
    Raises:
        FileNotFoundError: If the file is not found in any candidates.
    """
    model_path = Path(model_path_str)
    
    candidates = [
        model_path,                                      # Direct path input
        PROJECT_ROOT / model_path,                       # <project_root>/<model_path>
        PROJECT_ROOT / "models" / model_path.name,       # <project_root>/models/<filename>
        FREEWAY_RL_DIR / model_path,                     # <freeway_rl_dir>/<model_path>
        FREEWAY_RL_DIR / "models" / model_path.name      # <freeway_rl_dir>/models/<filename>
    ]
    
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        except Exception:
            continue
            
    # Compile diagnostic error message
    tried_paths = []
    for c in candidates:
        try:
            tried_paths.append(str(c.resolve()))
        except Exception:
            tried_paths.append(str(c))
            
    tried_paths_str = "\n".join(f"  - {p}" for p in tried_paths)
    
    raise FileNotFoundError(
        f"Không tìm thấy file model!\n"
        f"Đường dẫn model đầu vào: {model_path_str}\n"
        f"Các đường dẫn chương trình đã thử:\n{tried_paths_str}\n"
        f"Hướng dẫn chạy đúng: Vui lòng lưu model tại thư mục 'models/' ở thư mục gốc của dự án hoặc chỉ định đúng đường dẫn."
    )

def resolve_checkpoint_path(checkpoint_path_str: str) -> Path:
    """
    Resolve the absolute path of a checkpoint file across multiple candidate directories.
    
    Args:
        checkpoint_path_str: Path to checkpoint provided by the user.
        
    Returns:
        The resolved Path object.
        
    Raises:
        FileNotFoundError: If the file is not found in any candidates.
    """
    checkpoint_path = Path(checkpoint_path_str)
    
    candidates = [
        checkpoint_path,                                       # Direct path input
        PROJECT_ROOT / checkpoint_path,                        # <project_root>/<checkpoint_path>
        PROJECT_ROOT / "checkpoints" / checkpoint_path.name,   # <project_root>/checkpoints/<filename>
        FREEWAY_RL_DIR / checkpoint_path,                      # <freeway_rl_dir>/<checkpoint_path>
        FREEWAY_RL_DIR / "checkpoints" / checkpoint_path.name  # <freeway_rl_dir>/checkpoints/<filename>
    ]
    
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        except Exception:
            continue
            
    tried_paths = []
    for c in candidates:
        try:
            tried_paths.append(str(c.resolve()))
        except Exception:
            tried_paths.append(str(c))
            
    tried_paths_str = "\n".join(f"  - {p}" for p in tried_paths)
    
    raise FileNotFoundError(
        f"Không tìm thấy file checkpoint!\n"
        f"Đường dẫn checkpoint đầu vào: {checkpoint_path_str}\n"
        f"Các đường dẫn chương trình đã thử:\n{tried_paths_str}\n"
        f"Hướng dẫn chạy đúng: Đảm bảo checkpoint tồn tại hoặc truyền đúng đường dẫn checkpoint để resume."
    )
