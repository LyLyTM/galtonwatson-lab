# galtonwatson-lab

Quá trình Galton–Watson tới hạn và quá trình rút gọn: các mô hình exact
quy mô nhỏ quanh xác suất lệch nhỏ và giới hạn hàm của quá trình rút gọn.

**English summary.** Exact small-scale models around critical
Galton–Watson processes and their reduced processes
`Z_{s,n} = #{ancestors at time s with descendants alive at time n}`.
We compute: survival `P(Z_t>0) ~ 2/(sigma^2 t)` for four offspring laws
(geometric case exact: `1/(t+1)`); the Yaglom exponential limit and its
slow approach; small deviations `P(Z_t=k) ~ c_k/t^2` for fixed `k`,
including the lattice-span factor (binary splitting, span 2, has
`c_2 = 8`, not 4); the exact reduced-process law by binomial thinning
(`P(Z_{s,n}=0) = P(Z_n=0)`, `E[Z_{s,n}] = P(Z_{n-s}>0)`), its conditional
Geometric limit given survival with mean `1/(1-u)`, `u = s/n`, and total
variation distance to that limit; two-sided conditioning on the final
population, where a small final population forces the reduced count
towards 1; truncated heavy tails in the infinite-variance (Slack)
regime and how truncation destroys the power law; and the extinction
time (median 1, infinite mean, truncated mean `~ 2 log M`). Standard
library only; rational quantities are exact `Fraction`s, large-time laws
are floats from an FFT of the iterated probability generating function,
cross-checked against exact DP to `1e-16`.

## Nguồn và phạm vi

- Bài báo: Ya. M. Khusanbaev, *Small deviation probabilities and
  functional limit theorems for reduced critical Galton-Watson processes
  with possibly infinite variance*, arXiv:2612.40840 (nộp 24/12/2026),
  https://arxiv.org/abs/2612.40840.
- Lab này **chỉ đọc abstract**: không tái lập công thức tiệm cận lệch
  nhỏ, hai định lý giới hạn hàm trong không gian Skorokhod `J_1`, hay
  xác suất chuyển của quá trình Markov giới hạn của bài báo (cần toàn
  văn). Abstract khẳng định các kết quả đó kể cả khi phương sai số con
  vô hạn với chỉ số biến thiên đều `alpha = 1`. Lab tự hình thức hoá các
  đối tượng hữu hạn thời gian xung quanh — sống sót, Yaglom, lệch nhỏ
  tại `k` cố định, quá trình rút gọn, điều kiện hoá hai phía, đuôi nặng
  cắt cụt — và đo tốc độ tiến tới các giới hạn cổ điển.

## Mô hình của lab

`Z_0 = 1`, mỗi cá thể sinh số con độc lập cùng phân phối, `E[X] = 1`
(tới hạn), phương sai `sigma^2`. Bốn luật số con: nhị phân `{0,2}` đều
(`sigma^2 = 1`, span lưới 2), đều trên `{0,1,2}` (`sigma^2 = 2/3`),
Poisson(1) (`sigma^2 = 1`, span 1), hình học `P(X=k) = 2^{-(k+1)}`
(`sigma^2 = 2`). Quá trình rút gọn `Z_{s,n}` đếm tổ tiên ở thời gian
`s` còn hậu duệ sống ở thời gian `n`. Luật exact của `Z_t` bằng hợp
thành đa thức `Fraction` (tới `t = 10`); luật t lớn bằng FFT của hàm
sinh xác suất lặp `f^{∘t}` trên căn đơn vị; luật rút gọn exact bằng
làm mỏng nhị thức (binomial thinning) trộn trên luật exact của `Z_s`;
luật đồng thời `(Z_{s,n}, Z_n)` bằng DP chập float cho điều kiện hoá
hai phía; đuôi nặng `P(X=k) ∝ k^{-(1+alpha)}` cắt cụt tại `k = 60000`,
chuẩn hoá lại để `E[X] = 1` đúng.

## Phát hiện chính

1. **Sống sót Kolmogorov, và một trường hợp đóng.** `t·P(Z_t>0)` tăng
   đơn điệu về `2/sigma^2` ở mọi luật đã đo: nhị phân 1,3890 → 1,9619
   tại `t = 10 → 400` (giới hạn 2), đều `{0,1,2}` 2,0287 → 2,9402
   (giới hạn 3), Poisson 1,5824 → 1,9812 (giới hạn 2). Luật hình học
   có dạng đóng exact `P(Z_t>0) = 1/(t+1)` nên `t·P = t/(t+1)`.
   Tính phổ quát theo `sigma^2`: Poisson và nhị phân cùng `sigma^2 = 1`
   có tỉ số sống sót → 1 (1,03 tại `t = 100`, 1,01 tại `t = 400`) dù
   span lưới khác nhau.
2. **Yaglom tiến chậm.** Nhị phân: `E[Z_t | sống]/t` = 0,6241 / 0,5697 /
   0,5322 / 0,5177 tại `t = 20/40/100/200`, giới hạn `sigma^2/2 = 0,5`
   tiến từ trên; `P(Z_t <= t/2 | sống)` = 0,5629 → 0,6210 so giới hạn
   `1 - e^{-1} = 0,6321`. Sai lệch cỡ `1/log`-ish: nhân đôi `t` chỉ
   đóng khoảng một phần ba khe còn lại.
3. **Lệch nhỏ tại k cố định và hệ số span.** `t^2·P(Z_t=k)` tăng về hằng
   số `c_k = span · (2/sigma^2) · (2/sigma^2)`: nhị phân `k=2` cho
   2,915 / 3,752 / 4,417 / 4,997 / 5,255 tại `t = 10/20/40/100/200`,
   giới hạn 8 (span 2 nhân đôi mật độ Yaglom tại 0) chứ không phải 4;
   `k=4` nhanh hơn (6,603 tại `t=200`); đều `{0,1,2}` `k=1` giới hạn 9
   mới đạt 4,674 tại `t=200`; Poisson `k=1` giới hạn 4 đạt 3,164. Đây
   là dạng hữu hạn của "xác suất lệch nhỏ" trong abstract: quần thể
   cuối bị chặn tốn đúng một bậc `1/t` nữa so với chỉ sống sót.
4. **Quá trình rút gọn exact bằng làm mỏng nhị thức.** Cho `Z_s = m`,
   `Z_{s,n} ~ Binomial(m, rho)` với `rho = P(Z_{n-s}>0)`, trộn trên
   luật exact của `Z_s`. Hệ quả exact kiểm chứng bằng `Fraction`:
   `P(Z_{s,n}=0) = P(Z_n=0)` và `E[Z_{s,n}] = rho`. Điều kiện hoá sống
   sót, kỳ vọng đúng bằng `P(Z_{n-s}>0)/P(Z_n>0)` và tiến về `1/(1-u)`
   từ dưới: `u=1/2` cho 1,7338 / 1,8256 / 1,8918 / 1,9356 tại
   `n = 20/40/80/160` (giới hạn 2); `u=3/4` cho 3,6616 tại `n=160`
   (giới hạn 4). Luật điều kiện hoá tiến về `Geometric(1-u)` trên
   `{1,2,...}`: khoảng cách biến thiên toàn phần tại `u=1/2` là
   0,1074 / 0,0704 / 0,0443 tại `n = 10/20/40` — giảm như `n^{-0,65}`
   trong khoảng đã đo, chậm hơn `1/sqrt(n)` một chút.
5. **Điều kiện hoá hai phía ép số tổ tiên.** Nhị phân `s=8, n=16` (luật
   đồng thời DP, biên đối chiếu FFT/làm mỏng khớp `1e-6`):
   `E[Z_{8,16} | Z_16 ∈ [2,4]] = 1,0552` (xác suất điều kiện 0,0290),
   `[2,8]` cho 1,1895, chỉ sống sót `Z_16 >= 2` cho 1,6988, `[10,20]`
   cho 1,9892, `Z_16 >= 24` cho 3,6070. Quần thể cuối nhỏ nhưng dương
   gần như ép đúng một tổ tiên sống sót — cơ chế hữu hạn đứng sau các
   giới hạn hàm dưới ràng buộc hai phía của bài báo.
6. **Đuôi nặng: chế độ Slack chỉ là chế độ trung gian khi cắt cụt.**
   `alpha=1,5` (phương sai cắt cụt 151): độ dốc log-log sống sót
   −1,72 / −1,86 / −1,89 / −1,85 trên các khoảng nhân đôi
   `t = 10→160`, gần số mũ Slack `−1/(alpha−1) = −2` và dốc hơn hẳn
   `−1` của phương sai hữu hạn. `alpha=1,75`: dốc −1,38…−1,48 so lý
   thuyết −1,33 (vượt quá do chuyển tiếp). `alpha=1,25`: chỉ đạt
   −2,41…−2,59 so lý thuyết −4, rồi cong về −2,03 — cắt cụt tại
   `k=60000` làm phương sai hữu hạn (765) nên cuối cùng luật
   `2/(sigma^2 t)` của phương sai hữu hạn thắng; muốn thấy số mũ
   Slack thật phải cho ngưỡng cắt cụt lớn theo `t`. Sống sót tại
   `t=40`: 0,00085 (`alpha=1,25`) < 0,00480 (`alpha=1,5`) < 0,04388
   (nhị phân): đuôi càng nặng, tuyệt chủng càng nhanh ở cùng trung
   bình 1.
7. **Thời gian tuyệt chủng: trung vị 1, kỳ vọng vô hạn.** Nhị phân
   `P(T>1) = 1/2` đúng, nhưng `E[min(T,M)]` = 3,3559 / 7,2949 /
   11,7843 / 16,3735 tại `M = 10/100/1000/10000`, tỉ số với `2 ln M`
   tăng 0,7287 → 0,8889: tăng logarit đúng hệ số `2/sigma^2`, nên
   `E[T] = ∞` dù một nửa số cây chết ngay thế hệ đầu.
8. **Ablation trung bình ≠ 1 phá vỡ mọi thứ.** Dưới tới hạn (0,9):
   sống sót 0,068091 → 0,000750 → 0,000004 tại `t = 10/50/100` (mũ,
   không phải `1/t`). Trên tới hạn (1,1): sống sót → `2/11 = 0,1818`
   đúng nghiệm nhỏ của `q = 9/20 + 11/20 q^2`, đã đạt 0,182432 tại
   `t=50`. Chế độ tới hạn là lưỡi dao: lệch trung bình 10% đổi hẳn
   dạng đuôi.

## Kiểm chứng

- 28 test `unittest`: trung bình/phương sai exact, `E[Z_t]=1`,
  `Var(Z_t)=sigma^2 t` exact, chẵn lẻ nhị phân, dạng đóng hình học,
  giới hạn Kolmogorov/Yaglom/lệch nhỏ, đẳng thức rút gọn exact, biên
  luật đồng thời đối chiếu FFT, dốc Slack, tăng logarit thời gian
  tuyệt chủng, ablation dưới/trên tới hạn.
- Benchmark 10 bảng (`python3 -m benchmarks.bench`, ~21 giây): sống sót
  bốn luật, Yaglom, lệch nhỏ, kỳ vọng/luật rút gọn, điều kiện hoá hai
  phía, đuôi nặng, thời gian tuyệt chủng, ablation, exact vs FFT
  (sai số tối đa `1,1e-16` tại `t=10`).

## Chạy

```bash
python3 -m unittest discover -s tests
python3 -m benchmarks.bench
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## Việc tiếp theo (v0.2)

- Đọc toàn văn đối chiếu công thức lệch nhỏ và xác suất chuyển giới
  hạn của bài báo, đặc biệt trường hợp `alpha = 1`.
- Quá trình rút gọn nhiều thời điểm: luật đồng thời
  `(Z_{s1,n}, Z_{s2,n})` và tính Markov tiệm cận.
- Đuôi nặng không cắt cụt bằng tổng đuôi tích phân, quét `alpha` gần 1.
- Điều kiện hoá hai phía khi cửa sổ `[a_n, b_n]` lớn theo `n`.
