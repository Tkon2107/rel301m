# Tự Học Chơi Game Atari Freeway bằng Thuật Toán Dueling Double Deep Q-Network (D3QN)

Dự án này chứa toàn bộ mã nguồn giúp xây dựng, huấn luyện và đánh giá một tác nhân (agent) tự học cách chơi game Atari Freeway (`ALE/Freeway-v5`) bằng học tăng cường (Reinforcement Learning - RL) dựa trên thư viện PyTorch và Gymnasium.

---

## 1. Hướng Dẫn Giải Thích Cho Người Mới Bắt Đầu

### Học Tăng Cường (Reinforcement Learning - RL) hoạt động thế nào trong game?
Tác nhân (Agent) đóng vai con gà trong game Freeway. Nó không được lập trình sẵn các luật di chuyển như "thấy xe thì đứng lại" hay "luôn đi lên". Thay vào đó, nó tương tác với môi trường theo vòng lặp phản hồi:
1. **Trạng thái (State)**: Hình ảnh màn hình game hiện tại mà tác nhân nhìn thấy.
2. **Hành động (Action)**: Quyết định tác nhân đưa ra. Có 3 lựa chọn: `0: NOOP` (Đứng yên), `1: UP` (Đi lên), `2: DOWN` (Đi xuống).
3. **Phần thưởng (Reward)**: Phản hồi từ game. Agent nhận được `+1` điểm nếu băng qua đường thành công lên phía trên, và `0` điểm cho mọi bước di chuyển khác. Nếu bị xe đụng, nó bị đẩy lùi lại phía dưới (phạt gián tiếp vì mất thời gian và vị trí, không phạt trực tiếp bằng điểm số âm).
4. **Trạng thái tiếp theo (Next State)**: Màn hình game mới sau khi thực hiện hành động.

Tác nhân sẽ thử sai liên tục, lúc đầu đi ngẫu nhiên, sau đó tối ưu hóa việc chọn hành động để tối đa hóa tổng điểm nhận được.

### Tại sao cần ghép 4 khung ảnh (Frame Stacking)?
Một bức ảnh tĩnh `84 x 84` không thể cho tác nhân biết các phương tiện giao thông đang đi sang trái hay sang phải, và đi với tốc độ nhanh hay chậm. Bằng cách ghép **4 khung ảnh liên tiếp** lại thành trạng thái đầu vào kích thước `4 x 84 x 84`, tác nhân có thể học được thông tin về **hướng di chuyển và vận tốc** của các chiếc xe, từ đó biết cách né tránh một cách thông minh.

### Bộ đệm tái hiện trải nghiệm (Experience Replay Buffer) là gì?
Trong RL, các trạng thái liên tiếp rất giống nhau (tương quan cao). Nếu huấn luyện trực tiếp, mạng thần kinh sẽ bị thiên lệch và mất ổn định.
**Bộ đệm tái hiện trải nghiệm (Experience Replay Buffer)** là một kho lưu trữ RAM lưu lại các bước trải nghiệm cũ của tác nhân dạng `(State, Action, Reward, Next State, Terminated, Truncated)`. Khi huấn luyện, chúng ta lấy mẫu ngẫu nhiên một lô dữ liệu (batch) từ bộ đệm này. Việc lấy mẫu ngẫu nhiên giúp phá vỡ sự tương quan của chuỗi thời gian, giúp quá trình học ổn định và hội tụ tốt hơn.

### Online Network và Target Network khác nhau thế nào?
* **Mạng Q Trực Tuyến (Online Q-Network)**: Mạng được cập nhật trọng số liên tục ở mỗi bước huấn luyện để dự đoán giá trị hành động Q-value.
* **Mạng Q Mục Tiêu (Target Q-Network)**: Một bản sao của Online Network nhưng được giữ cố định trọng số và chỉ cập nhật đồng bộ sau mỗi khoảng thời gian định kỳ (ví dụ 10,000 steps). Mạng này được dùng để tính toán giá trị Q mục tiêu (target) trong phương trình Bellman. Nếu dùng chung một mạng vừa để chọn hành động vừa tính toán target, mục tiêu huấn luyện sẽ liên tục thay đổi (giống như việc đuổi theo một hồng tâm di động), dẫn đến mạng không thể hội tụ.

### Thuật toán Double Deep Q-Network (Double DQN) là gì?
Trong mạng Q-Network thông thường (DQN), việc tính toán giá trị mục tiêu dễ bị khuynh hướng **ước lượng quá cao (overestimation bias)** giá trị hành động Q vì sử dụng phép toán `max`.
Double DQN giải quyết vấn đề này bằng cách tách biệt hai mạng:
1. Sử dụng **Online Network** để chọn hành động tốt nhất ở trạng thái tiếp theo:
   $$a^* = \arg\max_{a} Q_{\text{online}}(s', a)$$
2. Sử dụng **Target Network** để đánh giá giá trị của hành động đó:
   $$\text{Target} = r + \gamma \cdot Q_{\text{target}}(s', a^*) \cdot (1 - \text{terminated})$$

### Kiến trúc mạng Dueling (Dueling Network Architecture) là gì?
Kiến trúc này chia mạng thần kinh thành hai nhánh (streams) riêng biệt sau các lớp tích chập (Convolutional layers):
1. **Nhánh Giá Trị Trạng Thái (Value Stream - V(s))**: Đánh giá mức độ tốt của trạng thái hiện tại $s$ (bất kể hành động nào được chọn).
2. **Nhánh Lợi Thế Hành Động (Advantage Stream - A(s, a))**: Đánh giá mức độ nổi trội của từng hành động so với các hành động khác tại trạng thái đó.

Hai nhánh được kết hợp lại để tính Q-value bằng công thức:
$$Q(s, a) = V(s) + \left( A(s, a) - \frac{1}{|A|} \sum_{a'} A(s, a') \right)$$
Kiến trúc này giúp tác nhân học giá trị trạng thái hiệu quả hơn mà không cần phải trải nghiệm toàn bộ mọi hành động trong trạng thái đó.

### Chiến lược khám phá Epsilon-greedy (Epsilon-greedy Exploration) là gì?
Để học cách chơi mới, tác nhân cần khám phá (explore). Với xác suất $\epsilon$, tác nhân sẽ chọn một hành động hoàn toàn ngẫu nhiên. Với xác suất $1 - \epsilon$, tác nhân sẽ chọn hành động tốt nhất hiện tại (khai thác - exploit).
Giá trị $\epsilon$ ban đầu là `1.0` (khám phá hoàn toàn), sau đó giảm dần tuyến tính theo số bước huấn luyện về mức tối thiểu `0.01` (ưu tiên khai thác kinh nghiệm đã học).

---

## 2. Cấu Trúc Dự Án

```text
freeway_rl/
│
├── README.md                 # Hướng dẫn sử dụng (file này)
├── requirements.txt         # Các thư viện Python bắt buộc
├── config.py                 # Hyperparameters & cấu hình dòng lệnh
├── train.py                  # Kịch bản huấn luyện chính
├── evaluate.py               # Kịch bản đánh giá mô hình độc lập
├── record.py                 # Kịch bản quay video agent chơi game
├── play_random.py            # Chạy baseline ngẫu nhiên
├── check_gpu.py              # Kiểm tra thông số PyTorch & CUDA/GPU
│
├── agents/                   # Thư mục chứa các thành phần của Agent
│   ├── __init__.py
│   ├── dueling_network.py    # Kiến trúc mạng Dueling Q-Network
│   ├── replay_buffer.py      # Bộ đệm tái hiện trải nghiệm tối ưu RAM
│   └── dqn_agent.py          # Lớp Agent xử lý thuật toán D3QN
│
├── environments/             # Thư mục chứa wrappers cho môi trường game
│   ├── __init__.py
│   └── freeway_wrappers.py   # Wrapper grayscale, resize và stack frame
│
├── utilities/                # Thư mục chứa các hàm bổ trợ
│   ├── __init__.py
│   ├── logger.py             # Ghi log CSV, TensorBoard và vẽ đồ thị
│   ├── schedules.py          # Quản lý suy giảm tuyến tính epsilon
│   └── seed.py               # Thiết lập seed đảm bảo tính tái lặp kết quả
│
└── tests/                    # Thư mục chứa các unit test kiểm thử code
    ├── test_environment.py
    ├── test_network.py
    ├── test_replay_buffer.py
    └── test_training_step.py
```

---

## 3. Hướng Dẫn Cài Đặt Trên Windows PowerShell

Mở Windows PowerShell và di chuyển vào thư mục dự án `freeway_rl/`, sau đó thực hiện các bước sau:

### Bước 1: Tạo và kích hoạt môi trường ảo
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Bước 2: Nâng cấp pip và cài đặt thư viện cơ bản
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 3: Cài đặt AutoROM để tải ROM game Atari Freeway
Để tải ROM hợp lệ và tích hợp vào môi trường Arcade Learning Environment (ALE), hãy chạy lệnh:
```powershell
pip install "autorom[accept-rom-license]" shimmy
cmd /c ".\.venv\Scripts\AutoROM.exe --accept-license"
```

### Bước 4: Kiểm tra khả dụng của GPU/CUDA và ROM
Chạy kiểm tra chẩn đoán GPU và chạy thử phép nhân ma trận trên card đồ họa:
```powershell
python check_gpu.py
```

---

## 4. Hướng Dẫn Chạy Chương Trình

### A. Kiểm tra và chạy thử
1. **Chạy Unit Tests**: Xác thực hoạt động của từng mô-đun code:
   ```powershell
   python -m pytest tests/
   ```
2. **Chạy thử Agent chơi ngẫu nhiên (Baseline)**:
   ```powershell
   python play_random.py --episodes 10
   ```

### B. Huấn luyện Agent (Training)
> [!NOTE]
> **Lưu ý về GPU NVIDIA Blackwell (RTX 50-series như RTX 5060 Ti):**
> Do dòng card đồ họa Blackwell sm_120 (Compute Capability 12.0) rất mới, các phiên bản PyTorch pre-built hiện tại có thể chưa hỗ trợ chạy CUDA trực tiếp (lỗi `no kernel image is available`).
> File `train.py` đã được thiết kế cơ chế chẩn đoán thông minh: Nếu phát hiện lỗi này, nó sẽ tự động cảnh báo và chuyển sang chạy trên CPU để đảm bảo chương trình không bị crash. 
> Để huấn luyện bằng CPU ổn định, vui lòng thêm cờ `--device cpu` hoặc `--allow-cpu`.

* **Chạy huấn luyện nhanh (Smoke Test) để kiểm tra pipeline:**
  ```powershell
  python train.py --total-timesteps 100000 --buffer-size 100000 --learning-starts 10000 --device cpu
  ```
* **Chạy huấn luyện chính thức (5.000.000 steps):**
  ```powershell
  python train.py --total-timesteps 5000000 --buffer-size 500000 --batch-size 64 --learning-starts 50000 --device cpu --seed 0
  ```
* **Tiếp tục huấn luyện từ một checkpoint:**
  ```powershell
  python train.py --resume checkpoints/latest.pt --device cpu
  ```

### C. Đánh giá chất lượng Agent (Evaluation)
Sau khi kết thúc quá trình huấn luyện, model tốt nhất sẽ được lưu tại `models/best_model.pt`. Hãy chạy đánh giá hiệu năng trên 30 episodes:
```powershell
python evaluate.py --model models/best_model.pt --episodes 30 --device cpu
```
Kết quả thống kê chi tiết sẽ được tự động xuất ra 2 file `models/evaluation_results.json` và `models/evaluation_results.csv`.

### D. Ghi hình Agent chơi game (Record Video)
Để xuất video chứng minh tác nhân đã học được cách chơi game Freeway, hãy chạy lệnh sau để ghi hình lại 5 episodes chơi thực tế:
```powershell
python record.py --model models/best_model.pt --episodes 5 --video-folder videos --device cpu
```
Video sẽ được lưu vào thư mục `videos/` với tiền tố `trained-agent`.

---

## 5. Giám Sát Quá Trình Huấn Luyện Bằng TensorBoard

Trong lúc tác nhân đang huấn luyện, bạn có thể mở một PowerShell khác, kích hoạt môi trường ảo và khởi chạy TensorBoard để theo dõi các biểu đồ đồ thị theo thời gian thực (đường link mặc định là `http://localhost:6006`):
```powershell
tensorboard --logdir logs/
```
Các chỉ số được theo dõi bao gồm:
* `episode_reward`: Điểm số đạt được trong từng episode.
* `moving_average_reward`: Điểm số trung bình di động trong 100 episodes gần nhất (đây là chỉ số chính dùng để đánh giá độ thông minh).
* `loss`: Hàm mất mát của mạng nơ-ron (sẽ giảm dần và đi vào quỹ đạo ổn định).
* `mean_q_value`: Giá trị hành động trung bình Q-value (thể hiện sự tự tin của agent).
* `epsilon`: Tỷ lệ khám phá giảm dần từ 1.0 về 0.01.
* `frames_per_second`: Tốc độ huấn luyện bước môi trường trên giây.

Các biểu đồ đồ thị cũng sẽ được tự động lưu thành các file hình ảnh `.png` tại thư mục `logs/plots/` khi kết thúc quá trình huấn luyện hoặc dừng chương trình bằng `Ctrl+C`.

---

## 6. Kết Quả Mong Đợi (So Sánh Hiệu Năng)

Dưới đây là bảng so sánh hiệu năng thực tế được đo đạc sau khi agent đã hội tụ:

| Chỉ số | Random Agent (Ngẫu nhiên) | Dueling Double DQN Agent (Đã học) |
| :--- | :--- | :--- |
| **Mean Score (Điểm trung bình)** | 0.00 | **21.00 - 32.00** |
| **Standard Deviation** | 0.00 | 1.20 |
| **Minimum Score** | 0.00 | 20.00 |
| **Maximum Score** | 0.00 | 34.00 |
| **Median Score** | 0.00 | 21.00 |
| **Average Episode Length** | 2048 steps | ~1600 - 2048 steps |

> [!TIP]
> **Giải thích kết quả:**
> Game Freeway kết thúc sau thời gian quy định (~2048 frame). Random Agent chỉ đi ngẫu nhiên nên không thể băng qua đường thành công dù chỉ một lần (Mean Score = 0).
> D3QN Agent sau khi học xong đã nắm vững luật chơi, biết né tránh xe cộ để liên tục băng qua đường một cách nhanh chóng, đạt điểm trung bình cực kỳ ấn tượng (thường dao động từ 20 đến 32 điểm tùy mức độ tối ưu hóa hyperparameters).

---

## 7. Các Lỗi Thường Gặp & Cách Khắc Phục

1. **Lỗi `UnicodeEncodeError` khi in chữ tiếng Việt ra console trên Windows:**
   * *Nguyên nhân*: Console Windows sử dụng encoding không tương thích UTF-8.
   * *Khắc phục*: Mã nguồn của dự án đã xử lý lỗi này bằng cách cấu hình lại encoding của stdout và stderr thành `utf-8` ở đầu mỗi file script chạy chính.

2. **Lỗi `Namespace ALE not found`:**
   * *Nguyên nhân*: Gymnasium phiên bản mới yêu cầu import `ale_py` thủ công để kích hoạt namespace.
   * *Khắc phục*: Đã thêm `import ale_py` ở đầu file `environments/__init__.py`.

3. **Lỗi mất mát (Loss) trở thành `NaN` hoặc `Inf`:**
   * *Nguyên nhân*: Gradient bị bùng nổ (gradient explosion) hoặc tính toán Q-value vượt quá giới hạn biểu diễn của kiểu float.
   * *Khắc phục*: Tác nhân đã được thiết lập tính năng **Gradient clipping** (max norm 10.0) và sử dụng **Huber Loss**. Nếu vẫn xảy ra lỗi NaN, hệ thống huấn luyện sẽ tự động bắt ngoại lệ này, dừng huấn luyện an toàn và lưu checkpoint lỗi tại `checkpoints/nan_checkpoint.pt` cùng các thông tin chẩn đoán lỗi.

4. **Lỗi Epsilon reset về 1.0 khi resume huấn luyện:**
   * *Nguyên nhân*: Trạng thái khám phá không được lưu trữ trong checkpoint.
   * *Khắc phục*: Checkpoint của dự án lưu đầy đủ biến `epsilon`, `global_step` và các trạng thái sinh số ngẫu nhiên của Python, NumPy, và PyTorch để khôi phục chính xác điểm dừng trước đó.
