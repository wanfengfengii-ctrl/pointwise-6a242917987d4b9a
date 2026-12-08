# recorder — 隔振台录波更正库

文件模拟的 Flash 式介质上的崩溃安全录波更正库。纯 Python 标准库实现
（Python ≥ 3.11），无第三方依赖。

## 介质与数据格式

- 介质固定 **6 段 × 9 页 × 4096 字节**（段、页均从 0 计），段是擦除单位。
- 每块录波 **4000 字节**，即 2000 个小端有符号 16 位样值
  （`recorder.encode_samples` / `decode_samples`）。
- 40 个点号 0–39，每块独占一页。页内记录布局：
  `magic(8) | seq(u64) | point(u16) | length(u32=4000) | crc32(u32) | block(4000) | 0xFF 填充(70)`，
  CRC 覆盖头部与块数据。

设备接口（`recorder.device.FileDevice` 为文件模拟实现，也可传入任何实现该
协议的设备对象）：

- `read(segment, page) -> bytes`（4096）
- `program(segment, page, data)`：向全 `0xFF` 页整页写入，按地址升序持久化
- `erase(segment)`：整段复为 `0xFF`，按段地址升序进行

## 公共 API

```python
import recorder
from recorder import FileDevice

dev = FileDevice("media-dir")          # 目录下每个段一个 segment-<s>.bin
blocks = [waveform(p) for p in range(40)]   # 40 个 4000 字节块，下标即点号

rec = recorder.format(dev, blocks)     # 装入全 0xFF 介质；返回实例
rec = recorder.open(dev)              # 重开并从介质恢复；返回实例

rec.replace(7, new_block)              # 单写者更正 0..39 中一点；成功返回即已确认
scan = rec.open_scan()                # 固定打开时点的快照
for point, block in scan:             # 升序 0..39 迭代 (点号, 原字节)
    ...

view = rec.open_scan().to_dict()      # 也可直接得到 {point: bytes}
```

`format` 还接受 `{point: block}` 映射、`(point, block)` 序列或
`40*4000` 字节拼接。非法点号、块数、块长，或向非空介质初始化，均抛
`ValueError` 且在任何设备写入之前校验完毕，介质不变。

## 崩溃与并发保证

- 更正为追加版本记录，旧记录不原地覆盖；空间不足时压实一个段：先把该段
  存活记录复制到段外空白页（新 seq、回读校验），索引切换到副本后才擦除
  旧段。
- 编程/擦除可在任意升序字节前缀后强停（测试钩子
  `FileDevice(crash_prefix=..., on_halt=...)` 与 `DeviceHalted`）。
  重开后每点只能是完整旧块或完整新块（CRC + 最高 seq 裁决）；已确认的
  更正必见新块；其余点逐字节不变；恢复后可继续更正。
- `open_scan()` 在调用时一次性捕获 40 个块字节，返回升序游标；旧扫描
  不受后续更正/压实/擦除影响。`replace` 由单写者锁串行化，扫描不取写锁，
  因此压实在设备操作处暂停时，另一线程可在恢复前打开并读完新扫描。
- 满载无故障按 0–39 循环更正 64 次全部成功；实测擦除次数约 13
  （预算 ≤ 128，不含初始化；`FileDevice.erase_count` 可计数）。

## 运行入口（`.pointwise-runtime.json`，均为 argv 数组）

```bash
python3 -B verify.py   # 全量 unittest：校验、预算、线程并发、前缀崩溃、子进程 SIGKILL
python3 -B demo.py     # 真实读回、预算、暂停扫描、子进程强停演示
```

- `verify` 失败以非零退出码退出。
- 测试中的子进程 worker：`scripts/crash_worker.py`
  （`prefix-kill` 确定性前缀 + 父进程 `SIGKILL`；`loop` 带确认日志的
  随机时刻强停）。
- 测试/演示产生的介质在 `work/` 与系统临时目录；`work/` 已被忽略。

## 目录

```
recorder/
  __init__.py     # format/open/Recorder/Scan + 记录编解码与压实引擎
  device.py       # 6x9x4096 文件设备、PauseGate、前缀崩溃钩子
  codec.py        # int16 样值编解码与确定性测试块
tests/test_recorder.py
scripts/crash_worker.py
verify.py         # verify 入口
demo.py           # demo 入口
.pointwise-runtime.json
```
