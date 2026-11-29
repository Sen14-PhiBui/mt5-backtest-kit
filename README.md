# mt5-backtest-kit

Bộ công cụ Python để **chạy, mô phỏng và kiểm định** EA MetaTrader 5 một cách trung thực, với một câu hỏi duy nhất:
*kết quả backtest này có đáng tin để chạy tiền thật không?*

*English summary at the bottom.*

| Module | Làm gì |
|---|---|
| `mt5kit.runner` | Chạy Strategy Tester MT5 bằng dòng lệnh cho nhiều kỳ (P1…P5 + liên tục), tự tạo `.ini`, copy `.ex5`/`.set`, gom report |
| `mt5kit.gate` | Đọc report `.htm` của MT5 → chấm PASS/FAIL theo bộ tiêu chí (mặc định: Rubric FX-QUANT v2), có kiểm định chống overfit |
| `mt5kit.ticksim` | Engine mô phỏng tick bằng Python theo đúng luật của MT5 Tester, để quét tham số nhanh trước khi xác nhận trên MT5 |
| `mt5kit.report`, `mt5kit.stats` | Thư viện dùng chung: đọc report, ghép lệnh, return ngày, bootstrap, Monte Carlo, DSR, Newey–West |

Phụ thuộc: chỉ `numpy` và `pandas`. Python ≥ 3.10. Runner chạy trên Windows (nơi MT5 chạy).

```
pip install -r requirements.txt
python tests/test_kit.py          # tự kiểm, không cần dữ liệu
```

---

## 1. Runner — chạy MT5 Strategy Tester từ dòng lệnh

1. Chép `examples/config.example.json`, sửa `terminal_exe`, `data_dir` (MT5: *File → Open Data Folder*), `symbol`, `timeframe`, `periods`.
2. Chạy:

```
python -m mt5kit.runner my_config.json MyEA.ex5 MyEA.set --tag MYEA_V1
python -m mt5kit.runner my_config.json MyEA.ex5 MyEA.set --tag MYEA_V1_R2 --set InpRisk=2.0 --only CONT
```

Mỗi kỳ → `reports/MYEA_V1_P1.htm`, … và tổng hợp `reports/MYEA_V1_results.json`.

Lưu ý:
- **Dùng một terminal riêng để backtest, không dùng terminal đang chạy live**: `.ini` đặt `ShutdownTerminal=1`, terminal tự tắt khi test xong.
- Terminal phải đã đăng nhập sẵn một tài khoản có lịch sử tick của symbol. Công cụ **không** ghi login/mật khẩu vào đâu cả.
- `model: 4` = *Every tick based on real ticks*. Gate sẽ đánh FAIL mọi report không phải "100% real ticks".
- Mỗi terminal chỉ chạy một test một lúc (runner tự chờ). Muốn song song thì cài nhiều terminal portable (`"portable": true`), và để ý RAM.

## 2. Gate — kết quả có đáng tin không?

```
python -m mt5kit.gate --cont reports/MYEA_V1_CONT.htm --periods reports/MYEA_V1_P1.htm reports/MYEA_V1_P2.htm ^
       reports/MYEA_V1_P3.htm reports/MYEA_V1_P4.htm reports/MYEA_V1_P5.htm ^
       --bench gold_D1.csv --m1 xau_m1.csv --spread 0.65 --contract 100 --trials 40
```

Ví dụ kết quả thật:

```
PRE   real_ticks      PASS  6 reports all 100% real ticks
PRE   deal_pairing    PASS  re-paired legs 22649.80 vs report net 22649.80
A     periods         PASS  5/5 periods positive
A     cagr            PASS  CAGR 112.2 %/yr (2025.03.01 - 2026.09.26)
A     pf              PASS  PF 4.23, 90 % lower bound 2.04
A     equity_dd       PASS  DD CONT 13.5%, P1 9.1%, P2 5.2%, P3 7.3%, P4 14.0%, P5 12.5%
A     win_rate        PASS  WR 68.8 % (closing deals)
A     trades          PASS  250 trades
A     close_days      PASS  88 distinct closing days
A     alpha           PASS  NW t(alpha) 3.27, beta 0.12, n 405
A     random_timing   PASS  EA net +22650 vs random P95 +5462, p 0.000
A     touch_fill      PASS  11 touched limit winners dropped: PF 4.23 -> 4.11
POST  dsr             PASS  DSR 0.999 (N 20, rho 0.5, Sharpe 2.52)
INFO  mc_dd95         info  MC DD95 12.1 % (compounded) -> lot x1.00 for 20 %
VERDICT: PASS
```

### Các tiêu chí

| Khối | Tiêu chí | Mặc định | Vì sao |
|---|---|---|---|
| PRE | Mọi report "100% real ticks" | bắt buộc | Backtest trên nến M1/OHLC tạo SL/TP ảo |
| PRE | Ghép lại lệnh từ bảng Deals khớp Net của report (±$1) | bắt buộc | Bảo đảm các thống kê sau đọc đúng lệnh |
| PRE | `--declaration`: file mô tả ứng viên được viết **trước** mọi report | tuỳ chọn | Chống "nhìn kết quả rồi mới chọn" |
| A | Số kỳ có lãi | ≥ 4/5 | Không phụ thuộc một giai đoạn may mắn |
| A | CAGR kỳ liên tục | ≥ 100 %/năm | Ngưỡng của Rubric gốc (rất cao, chỉnh được) |
| A | Profit Factor, và cận dưới 90 % (block bootstrap) | ≥ 1.30 và ≥ 1.10 | PF là ước lượng, nhìn cận dưới chứ không nhìn điểm |
| A | Equity DD relative ở **mọi** kỳ | ≤ 25 % | |
| A | Win rate (deal đóng) | ≥ 45 % | |
| A | Số lệnh / số ngày có lệnh đóng | ≥ 80 / ≥ 60 | Mẫu đủ lớn; 50 lệnh đóng cùng một ngày ≠ 50 quan sát |
| A | `--bench`: t(alpha) Newey–West vs benchmark | ≥ 2.0 | Lãi có phải chỉ là beta của tài sản (vd. vàng tăng)? |
| A | `--m1`: random timing p | < 0.05 | Cùng lệnh, cùng lot, cùng thời gian giữ, nhưng vào ngẫu nhiên → EA có hơn may rủi? |
| A | `--m1`: touch-fill haircut (lệnh limit) | PF ≥ 1.20 | Lệnh limit giá chỉ chạm tới thì ngoài đời thường không khớp |
| POST | `--trials N` ≥ 10: Deflated Sharpe Ratio | ≥ 0.90 | Thử 200 cấu hình thì cấu hình đẹp nhất có lãi do may là chuyện bình thường |
| INFO | Monte Carlo DD95 (10 000 lần đảo thứ tự lệnh theo khối) | — | Hệ số lot để DD95 về mục tiêu 20 % |

Ngưỡng nào cũng sửa được: `--thresholds my.json`, ví dụ `{"cagr_min": 0.30, "dd_max": 20, "wr_min": 35}`.
Danh sách đầy đủ: `DEFAULTS` trong `mt5kit/gate.py`.

**`--trials` là trung thực với chính mình**: đếm *mọi* cấu hình/biến thể bạn đã thử cho ý tưởng này, kể cả bản bỏ đi.

Định dạng dữ liệu phụ: `--bench` là CSV `time,close` nến D1 của benchmark; `--m1` là CSV `time,open,high,low,close` nến M1
của symbol test, **giờ server giống tester**. Cả hai nhận luôn file export từ MT5 (*View → Symbols → Bars → Export*).

## 3. Tick simulator — quét tham số nhanh, giống MT5

```python
from mt5kit.ticksim import Simulator, Strategy, Symbol, Ticks, xau_session

class MyEA(Strategy):
    def prepare(self, m1):          # m1 = nến bid M1; tính trước tín hiệu bằng pandas (nhanh)
        ...
    def on_minute(self, j, sim):    # tick đầu tiên của phút j, trong phiên, SAU khi tester kiểm SL/TP
        if sim.pos is None and self.signal[j] > 0:
            sim.buy(sim.lots_for_risk(1.0, 5.0), sl=sim.ask - 5.0)

ticks = Ticks.from_csv("XAUUSD_ticks.csv")     # time,bid,ask (giờ server)
sym = Symbol(contract=100, digits=3, swap_long=-40, swap_short=20, session=xau_session)
r = Simulator(ticks, sym).run(MyEA(), "2025-03-01", "2025-06-01")
print(r["net"], r["pf"], r["dd_rel_pct"], r["trades"]); r["log"]   # từng lệnh
```

Ví dụ đầy đủ: `examples/ema_cross_sim.py` (chạy ngay trên tick giả lập, không cần dữ liệu; đây là ví dụ học, **không** phải hệ thống có lãi).

Các luật của MT5 Tester mà engine tái tạo (đã đối chiếu từng lệnh với report MT5 thật trên XAUUSD real ticks, lệch ≤ vài cent):

1. Nến dựng từ giá **bid**; EA ra quyết định ở tick đầu của nến mới, dùng nến đã đóng.
2. Mỗi tick, tester kiểm SL/TP **trước** `OnTick`; SL khớp tại **giá của tick vượt qua** (bid với lệnh buy, ask với lệnh sell), tức là có trượt giá thật khi gap.
3. Ngoài phiên giao dịch của symbol: SL không khớp, lệnh bị từ chối, nhưng thời điểm "nến mới" vẫn bị tiêu (mất tín hiệu nến đó).
4. Swap tính theo lot ở mỗi lần qua đêm, **×3 vào thứ Tư** (chỉnh được).
5. `ToDate` **không bao gồm** (test dừng lúc 00:00 ngày ToDate); vị thế còn mở đóng ở tick cuối ("end of test").
6. DD = "Equity Drawdown Relative" của MT5: max theo từng tick của (đỉnh equity − equity) / đỉnh equity.

Quy trình khuyên dùng: viết lại logic EA trong `Strategy` → chạy **cùng một kỳ** trên MT5 và trên sim → so từng lệnh (giờ vào/ra, giá, lot) cho tới khi khớp → chỉ khi đó mới dùng sim để quét tham số → xác nhận ứng viên cuối trên MT5 bằng runner + gate.

Giới hạn (cố ý giữ đơn giản): một vị thế tại một thời điểm; EA hành động ở tick đầu mỗi phút (đủ cho EA theo nến, chưa đủ cho scalper từng tick); phiên, swap, spread lấy từ cấu hình chứ không đọc từ broker.

---

## Cảnh báo

Đây là công cụ nghiên cứu, không phải lời khuyên đầu tư. Một EA PASS gate vẫn có thể thua lỗ khi chạy thật (thay đổi chế độ thị trường, spread/slippage của broker, lỗi vận hành).
Hãy chạy forward test trên tài khoản demo hoặc vốn nhỏ trước.

## License

MIT — xem `LICENSE`.

---

## English summary

`mt5-backtest-kit` = three tools for honest MetaTrader 5 EA research, numpy + pandas only:

- **runner** — `python -m mt5kit.runner config.json EA.ex5 EA.set --tag NAME`: runs the MT5 Strategy Tester headless for every period in the config (writes the tester `.ini`, copies `.ex5` / `.set`, collects the `.htm` reports). Use a dedicated tester terminal, never your live one.
- **gate** — `python -m mt5kit.gate --cont CONT.htm --periods P*.htm [--bench D1.csv] [--m1 M1.csv --spread S] [--trials N]`: PASS/FAIL from MT5 reports. Trust checks (100 % real ticks, deals re-paired to the report net), performance (positive periods, CAGR, PF with bootstrap lower bound, equity DD in every period, win rate, sample size, Newey–West alpha vs a benchmark, random-timing null, limit touch-fill haircut), overfitting (Deflated Sharpe Ratio for N trials), Monte Carlo DD95 lot sizing. All thresholds are configurable (`--thresholds my.json`); defaults are an aggressive house standard (CAGR ≥ 100 %/yr).
- **ticksim** — a tick simulator that follows the MT5 tester's rules (bid bars, stops checked before OnTick and filled at the crossing tick, session gaps, triple Wednesday swap, exclusive ToDate, tick-level equity drawdown) so parameter scans run in seconds; confirm in MT5 afterwards.

`python tests/test_kit.py` runs the self-checks without any data.
