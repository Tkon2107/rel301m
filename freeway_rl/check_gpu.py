import sys
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import torch

def check_gpu() -> bool:
    """
    Check and print PyTorch, CUDA and GPU availability details.
    Perform a quick tensor operation on GPU to verify functionality.
    
    Returns:
        True if CUDA is fully available and verified, False otherwise.
    """
    print("=" * 60)
    print("KIỂM TRA CẤU HÌNH PHẦN CỨNG & CUDA")
    print("=" * 60)
    
    # 1. PyTorch version
    print(f"Phiên bản PyTorch: {torch.__version__}")
    
    # 2. CUDA version used by PyTorch
    cuda_ver = torch.version.cuda
    print(f"Phiên bản CUDA mà PyTorch đang dùng: {cuda_ver if cuda_ver else 'N/A'}")
    
    # 3. CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA khả dụng: {cuda_available}")
    
    if not cuda_available:
        print("\n[CẢNH BÁO] CUDA không khả dụng!")
        print("Các nguyên nhân có thể xảy ra:")
        print(" 1. Chưa cài đặt driver NVIDIA tương thích.")
        print(" 2. Phiên bản PyTorch được cài đặt không tích hợp CUDA (phiên bản CPU-only).")
        print(" 3. GPU NVIDIA không được phát hiện trên hệ thống này.")
        print(" 4. Cài đặt biến môi trường CUDA_VISIBLE_DEVICES không chính xác.")
        print("\nVui lòng tham khảo hướng dẫn cài đặt PyTorch với CUDA tại: https://pytorch.org/")
        print("=" * 60)
        return False
        
    # 4. GPU Details
    gpu_id = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(gpu_id)
    compute_cap = torch.cuda.get_device_capability(gpu_id)
    total_mem = torch.cuda.get_device_properties(gpu_id).total_memory
    total_mem_gb = total_mem / (1024 ** 3)
    
    print(f"ID GPU đang dùng: {gpu_id}")
    print(f"Tên GPU: {gpu_name}")
    print(f"Compute Capability: {compute_cap[0]}.{compute_cap[1]}")
    print(f"Dung lượng VRAM: {total_mem_gb:.2f} GB")
    
    # 5. Device currently assigned
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị đang được dùng để chạy tính toán: {device}")
    
    # 6. Test Tensor Operation
    print("\nThực hiện phép tính kiểm thử trên GPU...")
    try:
        a = torch.randn(1000, 1000, device=device)
        b = torch.randn(1000, 1000, device=device)
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        print("-> Phép tính nhân ma trận 1000x1000 trên GPU thành công!")
        print("=" * 60)
        return True
    except Exception as e:
        print(f"-> [THẤT BẠI] Lỗi xảy ra khi chạy tính toán trên GPU: {e}")
        print("=" * 60)
        return False

if __name__ == "__main__":
    success = check_gpu()
    sys.exit(0 if success else 1)
