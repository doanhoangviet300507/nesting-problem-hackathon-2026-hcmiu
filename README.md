# Hybrid SOTA 5-Tier 2D Irregular Nesting Solver (IT Hackathon 2026)

Kiến trúc tối ưu hóa **WA nhỏ nhất trước (tối đa số bộ hoàn chỉnh `n`)**, **Thời gian chạy nhanh nhất sau** (khi WA chênh lệch $< 0{,}01\text{ mm}^2$), đảm bảo **0% vi phạm** và **0% vượt quá 120 giây**.

## Kiến trúc 5 Tầng
- **Tầng 0 (`solver/tier0_geometry.py`, `solver/tier0_bounds.py`)**: Chuẩn hóa đa giác & hình tròn chính xác `float64`, tập góc hướng dữ liệu, phát hiện hõm lõm (`convex_hull \ P`), Local Float32 SDF, và cận trên toán học an toàn 100% (`n_UB`: Minkowski/Brunn-Minkowski $0{,}5\text{ mm}$ + vừa khung + đĩa nội tiếp).
- **Tầng 1 (`solver/tier1_init.py`)**: Khởi tạo siêu tốc đa chiến lược (`Periodic Super-Tile + Interlocking Pitch`, `Homogeneous Ribbon`, `True-Shape BLF + Concave Pocket Fill`). Chạm `n_UB` là thoát ngay ($< 1\text{s}$).
- **Tầng 2 (`solver/tier2_cdgls.py`, `native/`)**: Tìm kiếm biên `n_best + 1` bằng **Oversized-Sheet Shrink Continuation** ($1{,}05 L \to L$) kết hợp **Collision-Driven Guided Local Search (CD-GLS)** trên góc xoay liên tục $\theta \in [0, 2\pi)$ (chạy trên lõi C++20 `solver/_native.so`, tự fallback sang NumPy nếu chưa biên dịch).
- **Tầng 3 (`solver/tier3_slp.py`)**: **Rotation-Aware Sequential LP** (SciPy HiGHS + Trust-Region) khóa khớp khoảng cách Euclid chính xác $\ge 1{,}00001\text{ mm}$.
- **Tầng 4 (`solver/tier4_controller.py`)**: Bộ điều phối Anytime 3 chế độ (Optimal tức thì / Thoát sớm khi rõ ràng vô nghiệm / Dốc toàn lực đến watchdog cứng 112s khi sát nút).
- **Tầng 5 (`solver/tier5_verifier.py`)**: Cổng kiểm định Vector Float64 khớp 1-1 với checker chính thức (phép quay số phức, biên $[0,L]\times[0,W]$, khe cắt $1\text{ mm}$ cho cả đa giác lõm & hình tròn).

## Cài đặt & Chạy nhanh
```bash
pip install -r requirements.txt
python3 native/build_native.py          # Biên dịch lõi C++20 (tùy chọn nhưng khuyên dùng)
pytest                                  # Chạy toàn bộ unit test & E2E test
python3 scripts/run_all.py              # Chạy toàn bộ pipeline: test -> benchmark -> vẽ SVG
```

## Chạy trên 1 file test bất kỳ
```bash
python3 nesting_solver.py dataset/sample/case_03_garment_set.json out.json --time-limit 120
python3 scripts/verify.py dataset/sample/case_03_garment_set.json out.json
python3 scripts/illustrate.py dataset/sample/case_03_garment_set.json out.json figures/out.svg
```
