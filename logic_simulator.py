"""
逻辑电路仿真器 (Logic Circuit Simulator)
=========================================

一个实用的门级数字电路仿真工具。
"""

from __future__ import annotations
from collections import deque
from typing import List, Optional, Dict, Set, Tuple
import json
import sys
import argparse
import os
import time


X = "X"


class Signal:
    _counter = 0

    def __init__(self, name: Optional[str] = None, value: str = X):
        if name is None:
            name = f"sig_{Signal._counter}"
            Signal._counter += 1
        self.name: str = name
        self.value: str = value
        self.driven_by: Optional[object] = None
        self.is_input: bool = False

    def __repr__(self):
        return f"Signal({self.name}={self.value})"


class Gate:
    def __init__(self, inputs: List[Signal], output: Signal, name: Optional[str] = None):
        self.inputs: List[Signal] = inputs
        self.output: Signal = output
        self.name: str = name or self.__class__.__name__
        if output.driven_by is not None:
            raise ValueError(
                f"Signal '{output.name}' already driven by '{output.driven_by.name}'"
            )
        output.driven_by = self

    def evaluate(self) -> str:
        raise NotImplementedError

    def _resolve(self, val: str) -> str:
        return val if val in ("0", "1") else X


class AndGate(Gate):
    def evaluate(self) -> str:
        for s in self.inputs:
            if self._resolve(s.value) == "0":
                self.output.value = "0"; return "0"
        for s in self.inputs:
            if self._resolve(s.value) == X:
                self.output.value = X; return X
        self.output.value = "1"; return "1"


class OrGate(Gate):
    def evaluate(self) -> str:
        for s in self.inputs:
            if self._resolve(s.value) == "1":
                self.output.value = "1"; return "1"
        for s in self.inputs:
            if self._resolve(s.value) == X:
                self.output.value = X; return X
        self.output.value = "0"; return "0"


class NotGate(Gate):
    def evaluate(self) -> str:
        v = self._resolve(self.inputs[0].value)
        if v == X: self.output.value = X; return X
        r = "1" if v == "0" else "0"
        self.output.value = r; return r


class XorGate(Gate):
    def evaluate(self) -> str:
        ones = 0
        for s in self.inputs:
            v = self._resolve(s.value)
            if v == X: self.output.value = X; return X
            if v == "1": ones += 1
        r = "1" if ones % 2 == 1 else "0"
        self.output.value = r; return r


class NandGate(Gate):
    def evaluate(self) -> str:
        and_val = AndGate.evaluate(self)
        r = "1" if and_val == "0" else ("0" if and_val == "1" else X)
        self.output.value = r; return r


class NorGate(Gate):
    def evaluate(self) -> str:
        or_val = OrGate.evaluate(self)
        r = "1" if or_val == "0" else ("0" if or_val == "1" else X)
        self.output.value = r; return r


class XnorGate(Gate):
    def evaluate(self) -> str:
        xor_val = XorGate.evaluate(self)
        r = "1" if xor_val == "0" else ("0" if xor_val == "1" else X)
        self.output.value = r; return r


class BufGate(Gate):
    def evaluate(self) -> str:
        v = self._resolve(self.inputs[0].value)
        self.output.value = v; return v


GATE_CLASSES: Dict[str, type] = {
    "AND": AndGate, "OR": OrGate, "NOT": NotGate,
    "XOR": XorGate, "NAND": NandGate, "NOR": NorGate,
    "XNOR": XnorGate, "BUF": BufGate,
}


class DFlipFlop:
    """
    D 触发器 —— 边沿触发记忆元件。

    关键特性：
    - Q 只在时钟上升沿更新为 D 的值
    - 在更新之前，必须先"采样"所有触发器的 D 值，再统一更新 Q
      否则移位寄存器等串联结构会出现数据穿透问题
    """

    def __init__(self, d: Signal, q: Signal, name: Optional[str] = None,
                 reset_value: str = "0"):
        self.d: Signal = d
        self.q: Signal = q
        self.name: str = name or "DFF"
        self.reset_value: str = reset_value
        q.driven_by = self
        q.value = reset_value

    def sample_d(self) -> str:
        return self.d.value if self.d.value in ("0", "1") else self.reset_value


class Circuit:
    def __init__(self, name: str = "circuit"):
        self.name: str = name
        self.signals: Dict[str, Signal] = {}
        self.gates: List[Gate] = []
        self.flip_flops: List[DFlipFlop] = []
        self.input_signals: List[Signal] = []
        self.output_signals: List[Signal] = []

    def add_signal(self, name: str, value: str = X) -> Signal:
        if name in self.signals:
            return self.signals[name]
        sig = Signal(name=name, value=value)
        self.signals[name] = sig
        return sig

    def add_input(self, name: str) -> Signal:
        sig = self.add_signal(name)
        sig.is_input = True
        self.input_signals.append(sig)
        return sig

    def add_output(self, name: str) -> Signal:
        sig = self.add_signal(name)
        self.output_signals.append(sig)
        return sig

    def add_gate(self, gate: Gate):
        self.gates.append(gate)

    def add_flip_flop(self, dff: DFlipFlop):
        self.flip_flops.append(dff)

    def set_input(self, name: str, value: str):
        if name not in self.signals:
            raise KeyError(f"Signal '{name}' not found")
        self.signals[name].value = value

    def set_inputs(self, assignments: Dict[str, str]):
        for name, value in assignments.items():
            self.set_input(name, value)

    def get_signal(self, name: str) -> str:
        if name not in self.signals:
            raise KeyError(f"Signal '{name}' not found")
        return self.signals[name].value

    def snapshot(self) -> Dict[str, str]:
        return {name: sig.value for name, sig in sorted(self.signals.items())}


class Waveform:
    """
    波形收集器 —— 记录每个信号在每个时间步的值。
    支持导出为 VCD (Value Change Dump) 或 CSV 表格格式。
    """

    def __init__(self, circuit: Circuit):
        self.circuit: Circuit = circuit
        self.timesteps: List[Dict[str, str]] = []
        self._prev: Dict[str, str] = {}

    def record(self, label: Optional[str] = None):
        snap = self.circuit.snapshot()
        snap_meta = dict(snap)
        if label:
            snap_meta["__label__"] = label
        self.timesteps.append(snap_meta)

    def to_vcd(self, timescale: str = "1ns") -> str:
        """
        导出为标准 VCD 格式。VCD 是业界标准波形格式，
        可被 GTKWave、ModelSim 等工具打开。
        """
        lines = []
        lines.append("$date")
        lines.append(f"    {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("$end")
        lines.append("$version")
        lines.append("    Logic Circuit Simulator v1.0")
        lines.append("$end")
        lines.append(f"$timescale {timescale} $end")

        sig_to_code: Dict[str, str] = {}
        code_counter = [0]
        def next_code():
            n = code_counter[0]
            code_counter[0] += 1
            chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            s = ""
            m = n
            while True:
                s = chars[m % len(chars)] + s
                m = m // len(chars) - 1
                if m < 0: break
            return "!" + s

        lines.append("$scope module logic_sim $end")
        for sig_name in sorted(self.circuit.signals.keys()):
            code = next_code()
            sig_to_code[sig_name] = code
            sig_type = "input" if self.circuit.signals[sig_name].is_input else (
                "output" if self.circuit.signals[sig_name] in self.circuit.output_signals else "wire"
            )
            lines.append(f"$var {sig_type} 1 {code} {sig_name} $end")
        lines.append("$upscope $end")
        lines.append("$enddefinitions $end")

        prev: Dict[str, str] = {}
        t = 0
        for step_idx, snap in enumerate(self.timesteps):
            lines.append(f"#{t}")
            t += 1
            changes = False
            for sig_name in sorted(snap.keys()):
                if sig_name.startswith("__"): continue
                if sig_name not in sig_to_code: continue
                val = snap[sig_name]
                if val not in ("0", "1"): val = "x"
                if prev.get(sig_name) != val:
                    lines.append(f"{val}{sig_to_code[sig_name]}")
                    prev[sig_name] = val
                    changes = True

        lines.append(f"#{t}")
        return "\n".join(lines) + "\n"

    def to_csv(self) -> str:
        """导出为人类可读的 CSV 表格"""
        if not self.timesteps:
            return ""
        keys = [k for k in sorted(self.timesteps[0].keys()) if not k.startswith("__")]
        has_label = any("__label__" in s for s in self.timesteps)
        header = ["step"]
        if has_label: header.append("label")
        header.extend(keys)
        lines = [",".join(header)]
        for i, snap in enumerate(self.timesteps):
            row = [str(i)]
            if has_label:
                row.append(snap.get("__label__", ""))
            row.extend(snap.get(k, "") for k in keys)
            lines.append(",".join(row))
        return "\n".join(lines) + "\n"

    def to_table(self) -> str:
        """导出为终端友好的 ASCII 表格"""
        if not self.timesteps:
            return "(empty waveform)"
        keys = [k for k in sorted(self.timesteps[0].keys()) if not k.startswith("__")]
        has_label = any("__label__" in s for s in self.timesteps)

        col_widths = {}
        col_widths["step"] = max(4, len(str(len(self.timesteps))))
        if has_label: col_widths["label"] = 10
        for k in keys:
            col_widths[k] = max(len(k), 1)

        def fmt_cell(s: str, w: int) -> str:
            return s.center(w)

        sep = "+" + "+".join("-" * col_widths[c] for c in (["step"] + (["label"] if has_label else []) + keys)) + "+"
        out = [sep]
        header_cells = [fmt_cell("Step", col_widths["step"])]
        if has_label: header_cells.append(fmt_cell("Label", col_widths["label"]))
        header_cells.extend(fmt_cell(k, col_widths[k]) for k in keys)
        out.append("|" + "|".join(header_cells) + "|")
        out.append(sep)

        for i, snap in enumerate(self.timesteps):
            cells = [fmt_cell(str(i), col_widths["step"])]
            if has_label:
                cells.append(fmt_cell(snap.get("__label__", ""), col_widths["label"]))
            cells.extend(fmt_cell(snap.get(k, "?"), col_widths[k]) for k in keys)
            out.append("|" + "|".join(cells) + "|")
        out.append(sep)
        return "\n".join(out)


class Simulator:
    """仿真引擎"""

    def __init__(self, circuit: Circuit):
        self.circuit: Circuit = circuit
        self._topo_order: List[Gate] = []
        self._has_loop: bool = False
        self._loop_signals: Set[str] = set()
        self._computed: bool = False
        self.waveform: Optional[Waveform] = None

    def _build_gate_graph(self) -> Tuple[Dict[Gate, Set[Gate]], Dict[Gate, int]]:
        graph: Dict[Gate, Set[Gate]] = {g: set() for g in self.circuit.gates}
        in_degree: Dict[Gate, int] = {g: 0 for g in self.circuit.gates}

        for gate in self.circuit.gates:
            for inp in gate.inputs:
                source = inp.driven_by
                if source is None:
                    continue
                if isinstance(source, Gate) and source in graph:
                    if gate not in graph[source]:
                        graph[source].add(gate)
                        in_degree[gate] += 1
        return graph, in_degree

    def _topological_sort(self) -> Tuple[List[Gate], bool, Set[str]]:
        graph, in_degree = self._build_gate_graph()
        queue: deque[Gate] = deque()
        for gate in self.circuit.gates:
            if in_degree.get(gate, 0) == 0:
                queue.append(gate)
        order: List[Gate] = []
        while queue:
            gate = queue.popleft()
            order.append(gate)
            for neighbor in graph[gate]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        has_loop = len(order) < len(self.circuit.gates)
        loop_signals: Set[str] = set()
        if has_loop:
            visited = set(order)
            for gate in self.circuit.gates:
                if gate not in visited:
                    loop_signals.add(gate.output.name)
                    for inp in gate.inputs:
                        loop_signals.add(inp.name)
        return order, has_loop, loop_signals

    def analyze(self, silent: bool = False) -> Tuple[bool, Set[str]]:
        self._topo_order, self._has_loop, self._loop_signals = self._topological_sort()
        self._computed = True
        if not silent:
            if self._has_loop:
                print(f"[ERROR] 组合环路! 涉及信号: {sorted(self._loop_signals)}")
            else:
                print(f"[OK] 无组合环路。组合门数: {len(self._topo_order)}, 触发器数: {len(self.circuit.flip_flops)}")
        return self._has_loop, self._loop_signals

    def evaluate_combinational(self):
        if not self._computed:
            self.analyze()
        if self._has_loop:
            raise RuntimeError(f"存在组合环路: {sorted(self._loop_signals)}")
        for gate in self._topo_order:
            gate.evaluate()

    def clock_step(self) -> Dict[str, str]:
        """
        执行一个完整的时钟周期。

        ╔══════════════════════════════════════════════════════╗
        ║  ★ 时序采样的关键修正 ★                              ║
        ║                                                      ║
        ║  旧的 buggy 实现:                                    ║
        ║    for dff in flip_flops:  dff.clock_edge()          ║
        ║  问题: 当 DFF1.Q → DFF2.D 时，DFF1 先更新了 Q，     ║
        ║  导致 DFF2 采样到的是新 Q，而不是上一拍的 Q，        ║
        ║  出现"数据穿透"——1 拍内数据穿过多个触发器。          ║
        ║                                                      ║
        ║  修正后的正确实现:                                   ║
        ║    ① 先对所有触发器采样 D 值 (全部基于上一拍 Q)      ║
        ║    ② 再统一把所有 Q 更新为刚才采样的 D 值            ║
        ║  这样所有触发器基于相同的旧状态同步推进。             ║
        ╚══════════════════════════════════════════════════════╝
        """
        self.evaluate_combinational()

        sampled = []
        for dff in self.circuit.flip_flops:
            sampled.append(dff.sample_d())

        for dff, val in zip(self.circuit.flip_flops, sampled):
            dff.q.value = val

        self.evaluate_combinational()

        return self.circuit.snapshot()

    def reset(self):
        for dff in self.circuit.flip_flops:
            dff.q.value = dff.reset_value
        for sig in self.circuit.signals.values():
            if sig.driven_by is None and not sig.is_input:
                sig.value = X
        for sig in self.circuit.input_signals:
            if sig.value not in ("0", "1"):
                sig.value = X
        if len(self.circuit.flip_flops) > 0 or len(self.circuit.gates) > 0:
            self.evaluate_combinational()

    def run(self, cycles: int,
            input_sequence: Optional[List[Dict[str, str]]] = None,
            record_waveform: bool = False,
            verbose: bool = True) -> List[Dict[str, str]]:
        if not self._computed:
            self.analyze(silent=not verbose)
        if self._has_loop:
            raise RuntimeError("存在组合环路")

        history: List[Dict[str, str]] = []

        if record_waveform:
            self.waveform = Waveform(self.circuit)
            self.waveform.record(label="init")

        if verbose:
            print(f"\n仿真: {self.circuit.name} ({cycles} 周期)")
            print("-" * 60)

        for cycle in range(cycles):
            if input_sequence and cycle < len(input_sequence):
                self.circuit.set_inputs(input_sequence[cycle])

            snap = self.clock_step()
            history.append(snap)

            if record_waveform and self.waveform:
                self.waveform.record(label=f"clk{cycle}")

            if verbose:
                ff_vals = {dff.q.name: dff.q.value for dff in self.circuit.flip_flops}
                out_vals = {s.name: s.value for s in self.circuit.output_signals}
                parts = [f"周期{cycle:3d}:"]
                if ff_vals: parts.append(f" FF={ff_vals}")
                if out_vals: parts.append(f" OUT={out_vals}")
                print(" ".join(parts))

        if verbose:
            print("-" * 60)
        return history


class NetlistLoader:
    """从 JSON 网表文件加载电路"""

    @staticmethod
    def load(path: str) -> Circuit:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return NetlistLoader.from_dict(data)

    @staticmethod
    def loads(text: str) -> Circuit:
        data = json.loads(text)
        return NetlistLoader.from_dict(data)

    @staticmethod
    def from_dict(data: dict) -> Circuit:
        """
        网表 JSON 格式:
        {
          "name": "my_circuit",
          "inputs": ["a", "b", "cin"],
          "outputs": ["s", "cout"],
          "signals": ["c1", "s1"],      // 可选，内部线网名
          "gates": [
            {"type": "XOR", "inputs": ["a", "b"], "output": "s1", "name": "g1"},
            {"type": "AND", "inputs": ["a", "b"], "output": "c1"},
            ...
          ],
          "flip_flops": [
            {"d": "d_in", "q": "q_out", "reset": "0", "name": "dff1"},
            ...
          ]
        }
        """
        name = data.get("name", "circuit")
        circuit = Circuit(name=name)

        input_names = data.get("inputs", [])
        output_names = data.get("outputs", [])
        signal_names = data.get("signals", [])

        all_names = set(input_names) | set(output_names) | set(signal_names)
        for g in data.get("gates", []):
            all_names.update(g.get("inputs", []))
            all_names.add(g["output"])
        for ff in data.get("flip_flops", []):
            all_names.add(ff["d"])
            all_names.add(ff["q"])

        for n in all_names:
            circuit.add_signal(n)

        for n in input_names:
            circuit.signals[n].is_input = True
            circuit.input_signals.append(circuit.signals[n])

        for n in output_names:
            circuit.output_signals.append(circuit.signals[n])

        for g in data.get("gates", []):
            gtype = g["type"].upper()
            if gtype not in GATE_CLASSES:
                raise ValueError(f"未知门类型: {gtype}")
            cls = GATE_CLASSES[gtype]
            in_sigs = [circuit.signals[i] for i in g["inputs"]]
            out_sig = circuit.signals[g["output"]]
            gname = g.get("name")
            circuit.add_gate(cls(in_sigs, out_sig, name=gname))

        for ff in data.get("flip_flops", []):
            d_sig = circuit.signals[ff["d"]]
            q_sig = circuit.signals[ff["q"]]
            reset = ff.get("reset", "0")
            fname = ff.get("name")
            circuit.add_flip_flop(DFlipFlop(d_sig, q_sig, name=fname, reset_value=reset))

        return circuit


def build_half_adder(circuit: Circuit, a: Signal, b: Signal,
                    sum_out: Signal, carry_out: Signal):
    circuit.add_gate(XorGate([a, b], sum_out, name="HA_XOR"))
    circuit.add_gate(AndGate([a, b], carry_out, name="HA_AND"))


def build_full_adder(circuit: Circuit, a: Signal, b: Signal, cin: Signal,
                     sum_out: Signal, cout: Signal):
    s1 = circuit.add_signal(f"fa_s1_{a.name}_{b.name}")
    c1 = circuit.add_signal(f"fa_c1_{a.name}_{b.name}")
    c2 = circuit.add_signal(f"fa_c2_{a.name}_{b.name}")
    build_half_adder(circuit, a, b, s1, c1)
    build_half_adder(circuit, s1, cin, sum_out, c2)
    circuit.add_gate(OrGate([c1, c2], cout, name="FA_OR"))


def build_ripple_carry_adder(width: int = 4) -> Circuit:
    circuit = Circuit(name=f"RCA{width}")
    for i in range(width):
        circuit.add_input(f"a_{i}")
        circuit.add_input(f"b_{i}")
        circuit.add_output(f"s_{i}")
    circuit.add_output(f"c_{width - 1}")
    c_in = circuit.add_signal("cin")
    c_in.value = "0"
    carry = c_in
    for i in range(width):
        c_out = circuit.signals[f"c_{width - 1}"] if i == width - 1 else circuit.add_signal(f"c_{i}")
        build_full_adder(circuit, circuit.signals[f"a_{i}"],
                         circuit.signals[f"b_{i}"], carry,
                         circuit.signals[f"s_{i}"], c_out)
        carry = c_out
    return circuit


def build_counter(width: int = 4) -> Circuit:
    circuit = Circuit(name=f"Counter{width}")
    q_bits, d_bits = [], []
    for i in range(width):
        d = circuit.add_signal(f"d_{i}")
        q = circuit.add_signal(f"q_{i}")
        circuit.add_output(f"q_{i}")
        circuit.add_flip_flop(DFlipFlop(d, q, name=f"DFF_{i}", reset_value="0"))
        d_bits.append(d); q_bits.append(q)
    for i in range(width):
        if i == 0:
            circuit.add_gate(NotGate([q_bits[0]], d_bits[0], name=f"INV_0"))
        else:
            carry_sig = circuit.add_signal(f"carry_{i}")
            if i == 1:
                circuit.add_gate(AndGate([q_bits[0]], carry_sig, name=f"AND_carry_1"))
            else:
                prev_carry = circuit.signals[f"carry_{i - 1}"]
                circuit.add_gate(AndGate([prev_carry, q_bits[i - 1]], carry_sig, name=f"AND_carry_{i}"))
            circuit.add_gate(XorGate([q_bits[i], carry_sig], d_bits[i], name=f"XOR_{i}"))
    return circuit


def build_shift_register(width: int = 4) -> Circuit:
    """
    构建 N 位移位寄存器: 串行输入，并行输出
    D_in -> DFF_0 -> DFF_1 -> DFF_2 -> ... -> DFF_N

    这是检验时序采样是否正确的关键用例。
    如果正确实现"先采样后更新"，则每拍数据只移动一级：
      clk0: D_in=1 → Q0=1, Q1=0, Q2=0, Q3=0
      clk1: D_in=0 → Q0=0, Q1=1, Q2=0, Q3=0
      clk2: D_in=0 → Q0=0, Q1=0, Q2=1, Q3=0
      ...
    如果有 bug (逐个更新)，数据会在一拍内穿透所有级。
    """
    circuit = Circuit(name=f"ShiftReg{width}")
    d_in = circuit.add_input("d_in")
    prev_q = d_in
    qs = []
    for i in range(width):
        d_sig = circuit.add_signal(f"d_{i}")
        q_sig = circuit.add_signal(f"q_{i}")
        circuit.add_output(f"q_{i}")
        circuit.add_gate(BufGate([prev_q], d_sig, name=f"BUF_{i}"))
        circuit.add_flip_flop(DFlipFlop(d_sig, q_sig, name=f"DFF_{i}", reset_value="0"))
        qs.append(q_sig)
        prev_q = q_sig
    return circuit


def build_loop_example() -> Circuit:
    circuit = Circuit(name="CombinationalLoop")
    a = circuit.add_signal("a")
    b = circuit.add_signal("b")
    circuit.add_gate(NotGate([a], b, name="NOT1"))
    circuit.add_gate(NotGate([b], a, name="NOT2"))
    return circuit


def bits_to_int(snapshot: Dict[str, str], prefix: str, width: int) -> int:
    val = 0
    for i in range(width):
        if snapshot.get(f"{prefix}_{i}") == "1":
            val |= (1 << i)
    return val


# ═══════════════════════════════════════════════════════════════════
#  自检测试套件
# ═══════════════════════════════════════════════════════════════════

class TestResult:
    def __init__(self, name: str, passed: bool, message: str = ""):
        self.name = name
        self.passed = passed
        self.message = message

    def __repr__(self):
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.name}" + (f"  — {self.message}" if self.message else "")


def test_ripple_carry_adder() -> TestResult:
    """测试 4 位行波进位加法器的正确性"""
    circuit = build_ripple_carry_adder(4)
    sim = Simulator(circuit)
    sim.analyze(silent=True)

    test_cases = [(0, 0), (1, 0), (3, 5), (7, 8), (15, 1), (9, 6), (15, 15)]
    for a_val, b_val in test_cases:
        a_dict = {f"a_{i}": "1" if (a_val >> i) & 1 else "0" for i in range(4)}
        b_dict = {f"b_{i}": "1" if (b_val >> i) & 1 else "0" for i in range(4)}
        circuit.set_inputs({**a_dict, **b_dict})
        sim.evaluate_combinational()
        s_val = bits_to_int(circuit.snapshot(), "s", 4)
        c_val = circuit.get_signal(f"c_3")
        total = s_val + (int(c_val) << 4) if c_val in ("0", "1") else s_val
        expected = a_val + b_val
        if total != expected:
            return TestResult("Ripple Carry Adder", False,
                              f"{a_val} + {b_val} = {total}, expected {expected}")
    return TestResult("Ripple Carry Adder", True, "all test cases pass")


def test_counter() -> TestResult:
    """测试 4 位同步计数器从 0 计到 16 再回绕"""
    circuit = build_counter(4)
    sim = Simulator(circuit)
    sim.analyze(silent=True)
    sim.reset()

    expected = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2]
    for i in range(len(expected)):
        snap = sim.clock_step()
        got = bits_to_int(snap, "q", 4)
        if got != expected[i]:
            return TestResult("4-bit Counter", False,
                              f"cycle {i}: got {got}, expected {expected[i]}")
    return TestResult("4-bit Counter", True, "counts correctly from 0..15, wraps to 0")


def test_shift_register() -> TestResult:
    """
    ★ 关键测试：验证时序采样修正是否生效 ★

    用 4 位移位寄存器，输入 1, 0, 0, 0, 0:
      - clk0 后: Q = 1000 (第 0 级捕获 1)
      - clk1 后: Q = 0100 (1 移到第 1 级)
      - clk2 后: Q = 0010 (1 移到第 2 级)
      - clk3 后: Q = 0001 (1 移到第 3 级)
      - clk4 后: Q = 0000 (1 移出)

    如果时序 bug 存在 (逐个更新触发器)，数据会在 clk0 就穿透到 Q3=1。
    """
    circuit = build_shift_register(4)
    sim = Simulator(circuit)
    sim.analyze(silent=True)
    sim.reset()

    inputs = ["1", "0", "0", "0", "0"]
    expected_list = [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ]
    for i, (inp, expected) in enumerate(zip(inputs, expected_list)):
        circuit.set_input("d_in", inp)
        snap = sim.clock_step()
        got = [1 if snap.get(f"q_{j}") == "1" else 0 for j in range(4)]
        if got != expected:
            return TestResult("Shift Register (Timing)", False,
                              f"cycle {i}: got {got}, expected {expected}. "
                              "Data may be punching through multiple stages in one cycle.")
    return TestResult("Shift Register (Timing)", True,
                      "data shifts exactly one stage per clock edge, no punch-through")


def test_combinational_loop() -> TestResult:
    """测试组合环路检测是否生效"""
    circuit = build_loop_example()
    sim = Simulator(circuit)
    has_loop, _ = sim.analyze(silent=True)
    if not has_loop:
        return TestResult("Combinational Loop Detection", False,
                          "failed to detect loop in two NOT gates connected in ring")
    raised = False
    try:
        sim.evaluate_combinational()
    except RuntimeError:
        raised = True
    if not raised:
        return TestResult("Combinational Loop Detection", False,
                          "evaluate_combinational did not raise on loop")
    return TestResult("Combinational Loop Detection", True,
                      "correctly detects ring of NOT gates and blocks evaluation")


def test_waveform_export() -> TestResult:
    """测试波形导出 (VCD 和 CSV) 是否生成合法内容"""
    circuit = build_counter(2)
    sim = Simulator(circuit)
    sim.analyze(silent=True)
    sim.reset()
    sim.run(4, record_waveform=True, verbose=False)

    if sim.waveform is None:
        return TestResult("Waveform Export", False, "waveform not created")

    vcd = sim.waveform.to_vcd()
    if "$timescale" not in vcd or "$var" not in vcd:
        return TestResult("Waveform Export", False, "VCD missing required headers")

    csv_text = sim.waveform.to_csv()
    if "step" not in csv_text:
        return TestResult("Waveform Export", False, "CSV missing header")

    return TestResult("Waveform Export", True, "VCD and CSV both generated")


def test_netlist_roundtrip() -> TestResult:
    """测试 JSON 网表的加载是否生成等价电路"""
    netlist_json = """
    {
      "name": "HalfAdder",
      "inputs": ["a", "b"],
      "outputs": ["s", "c"],
      "gates": [
        {"type": "XOR", "inputs": ["a", "b"], "output": "s", "name": "xor1"},
        {"type": "AND", "inputs": ["a", "b"], "output": "c", "name": "and1"}
      ]
    }
    """
    circuit = NetlistLoader.loads(netlist_json)
    sim = Simulator(circuit)
    sim.analyze(silent=True)

    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        circuit.set_inputs({"a": str(a), "b": str(b)})
        sim.evaluate_combinational()
        expected_s = a ^ b
        expected_c = a & b
        got_s = int(circuit.get_signal("s")) if circuit.get_signal("s") in ("0", "1") else -1
        got_c = int(circuit.get_signal("c")) if circuit.get_signal("c") in ("0", "1") else -1
        if got_s != expected_s or got_c != expected_c:
            return TestResult("Netlist Loader", False,
                              f"a={a}, b={b}: s={got_s}, c={got_c}, expected s={expected_s}, c={expected_c}")
    return TestResult("Netlist Loader", True, "half-adder from JSON netlist works correctly")


ALL_TESTS = [
    test_ripple_carry_adder,
    test_counter,
    test_shift_register,
    test_combinational_loop,
    test_waveform_export,
    test_netlist_roundtrip,
]


def run_self_tests() -> int:
    """运行所有内置自检，打印报告，返回失败数"""
    print("=" * 70)
    print(f"  逻辑电路仿真器 自检  (共 {len(ALL_TESTS)} 项)")
    print("=" * 70)
    passed = 0
    failed = 0
    for test_fn in ALL_TESTS:
        try:
            result = test_fn()
        except Exception as e:
            result = TestResult(test_fn.__name__, False, f"exception: {e}")
        print(f"  {result}")
        if result.passed:
            passed += 1
        else:
            failed += 1
    print("=" * 70)
    print(f"  结果: {passed} 通过, {failed} 失败 / 共 {len(ALL_TESTS)} 项")
    print("=" * 70)
    return failed


# ═══════════════════════════════════════════════════════════════════
#  命令行接口
# ═══════════════════════════════════════════════════════════════════

def parse_input_vector(vec_str: str) -> Dict[str, str]:
    """
    解析输入向量字符串，支持格式:
      "a=1,b=0,cin=1"          → {'a': '1', 'b': '0', 'cin': '1'}
      "a=0101,b=0011"          (会自动展开成逐位)
    """
    result: Dict[str, str] = {}
    for part in vec_str.split(","):
        part = part.strip()
        if not part: continue
        if "=" not in part:
            raise ValueError(f"无法解析输入: '{part}', 应为 name=value")
        name, value = part.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) > 1 and all(c in "01" for c in value):
            bits = value[::-1]
            for i, b in enumerate(bits):
                result[f"{name}_{i}"] = b
        else:
            result[name] = value
    return result


def parse_input_sequence_file(path: str) -> List[Dict[str, str]]:
    """从文件加载输入序列，每行一个输入向量 (逗号或空格分隔)"""
    result = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            result.append(parse_input_vector(line))
    return result


def main_cli(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        prog="logic_sim",
        description="逻辑电路仿真器 —— 支持组合/时序电路、VCD 波形、自检"
    )
    sub = parser.add_subparsers(dest="command", help="子命令")

    p_test = sub.add_parser("selftest", help="运行内置自检测试")

    p_sim = sub.add_parser("simulate", help="从网表文件仿真电路")
    p_sim.add_argument("-n", "--netlist", required=True, help="JSON 网表文件路径")
    p_sim.add_argument("-c", "--cycles", type=int, default=1, help="时钟周期数 (时序电路)")
    p_sim.add_argument("-i", "--inputs", default=None,
                       help='输入向量, 如 "a=1,b=0" 或 "a=0101,b=0011"')
    p_sim.add_argument("-f", "--inputs-file", default=None,
                       help="输入序列文件, 每行一个输入向量")
    p_sim.add_argument("-o", "--output", default=None,
                       help="输出 VCD/CSV 波形文件路径 (按扩展名判断)")
    p_sim.add_argument("-t", "--table", action="store_true",
                       help="在终端打印波形表格")
    p_sim.add_argument("--analyze-only", action="store_true",
                       help="只分析电路 (检查环路)，不仿真")

    p_ex = sub.add_parser("demo", help="运行内置演示电路")
    p_ex.add_argument("demo_name", nargs="?", default="all",
                      choices=["all", "adder", "counter", "shiftreg", "loop", "register"],
                      help="要运行的演示 (默认 all)")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "selftest":
        failures = run_self_tests()
        return 0 if failures == 0 else 1

    if args.command == "demo":
        return run_demos(args.demo_name)

    if args.command == "simulate":
        if not os.path.exists(args.netlist):
            print(f"[ERROR] 网表文件不存在: {args.netlist}")
            return 2
        try:
            circuit = NetlistLoader.load(args.netlist)
        except Exception as e:
            print(f"[ERROR] 加载网表失败: {e}")
            return 3

        sim = Simulator(circuit)
        has_loop, loop_sigs = sim.analyze()
        if args.analyze_only:
            return 1 if has_loop else 0
        if has_loop:
            print("[ERROR] 存在组合环路，终止仿真")
            return 1

        sim.reset()

        input_sequence = None
        if args.inputs_file:
            if not os.path.exists(args.inputs_file):
                print(f"[ERROR] 输入文件不存在: {args.inputs_file}")
                return 2
            input_sequence = parse_input_sequence_file(args.inputs_file)
        elif args.inputs:
            single = parse_input_vector(args.inputs)
            input_sequence = [single] * args.cycles

        record = bool(args.output) or args.table
        history = sim.run(args.cycles, input_sequence=input_sequence,
                          record_waveform=record, verbose=True)

        if args.output and sim.waveform:
            ext = os.path.splitext(args.output)[1].lower()
            if ext == ".vcd":
                content = sim.waveform.to_vcd()
            elif ext == ".csv":
                content = sim.waveform.to_csv()
            else:
                content = sim.waveform.to_vcd()
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"[OK] 波形已写入 {args.output}")

        if args.table and sim.waveform:
            print()
            print(sim.waveform.to_table())

        return 0

    return 0


# ═══════════════════════════════════════════════════════════════════
#  内置演示 (兼容旧的交互式演示)
# ═══════════════════════════════════════════════════════════════════

def demo_ripple_carry_adder():
    print("\n" + "═" * 70)
    print("  演示 1：4 位行波进位加法器 (纯组合)")
    print("═" * 70)
    width = 4
    circuit = build_ripple_carry_adder(width)
    sim = Simulator(circuit)
    sim.analyze()
    print(f"\n  {'a':>4} + {'b':>4} = {'sum':>5}  c_out")
    print("  " + "-" * 32)
    for a_val, b_val in [(3, 5), (7, 8), (15, 1), (0, 0), (9, 6), (15, 15)]:
        a_dict = {f"a_{i}": "1" if (a_val >> i) & 1 else "0" for i in range(width)}
        b_dict = {f"b_{i}": "1" if (b_val >> i) & 1 else "0" for i in range(width)}
        circuit.set_inputs({**a_dict, **b_dict})
        sim.evaluate_combinational()
        s_val = bits_to_int(circuit.snapshot(), "s", width)
        c_val = circuit.get_signal(f"c_{width - 1}")
        total = s_val + (int(c_val) << width) if c_val in ("0", "1") else s_val
        print(f"  {a_val:>4} + {b_val:>4} = {total:>5}  {c_val:>3}")


def demo_counter():
    print("\n" + "═" * 70)
    print("  演示 2：4 位同步计数器 (时序)")
    print("═" * 70)
    circuit = build_counter(4)
    sim = Simulator(circuit)
    sim.analyze()
    sim.reset()
    print(f"\n  初始状态: Q = {bits_to_int(circuit.snapshot(), 'q', 4)}")
    print(f"\n  {'周期':>4} | {'Q':>6} | 十进制")
    print("  " + "-" * 26)
    for cycle in range(20):
        snap = sim.clock_step()
        q_val = bits_to_int(snap, "q", 4)
        q_bin = format(q_val, "04b")
        print(f"  {cycle + 1:>4} | {q_bin:>6} | {q_val:>4}")


def demo_shift_register():
    print("\n" + "═" * 70)
    print("  演示 3：4 位移位寄存器 (★ 验证时序采样修正)")
    print("═" * 70)
    circuit = build_shift_register(4)
    sim = Simulator(circuit)
    sim.analyze()
    sim.reset()
    print("\n  输入序列: 1, 0, 0, 0, 0 (d_in)")
    print("  正确行为: 每拍数据只移动一级")
    print("  若存在时序 bug: 数据会在一拍内穿透到最后一级\n")
    print(f"  {'周期':>4} | d_in | Q0 Q1 Q2 Q3")
    print("  " + "-" * 30)
    inputs = ["1", "0", "0", "0", "0"]
    for cycle, inp in enumerate(inputs):
        circuit.set_input("d_in", inp)
        snap = sim.clock_step()
        qs = "  ".join(snap.get(f"q_{i}", "?") for i in range(4))
        print(f"  {cycle + 1:>4} |   {inp}  | {qs}")


def demo_loop_detection():
    print("\n" + "═" * 70)
    print("  演示 4：组合环路检测")
    print("═" * 70)
    circuit = build_loop_example()
    sim = Simulator(circuit)
    has_loop, sigs = sim.analyze()
    print(f"\n  电路: 两个 NOT 门首尾相连 (NOT(a)=b, NOT(b)=a)")
    print(f"  检测结果: {'有环路' if has_loop else '无环路'}")
    print(f"  涉及信号: {sorted(sigs)}")
    try:
        sim.evaluate_combinational()
    except RuntimeError as e:
        print(f"  求值被正确拒绝: {e}")


def demo_register_waveform():
    print("\n" + "═" * 70)
    print("  演示 5：计数器 + VCD 波形导出")
    print("═" * 70)
    circuit = build_counter(3)
    sim = Simulator(circuit)
    sim.analyze()
    sim.reset()
    sim.run(10, record_waveform=True, verbose=False)
    print()
    if sim.waveform:
        print(sim.waveform.to_table())
        vcd_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "counter_waveform.vcd")
        with open(vcd_path, "w", encoding="utf-8") as f:
            f.write(sim.waveform.to_vcd())
        print(f"\n  [OK] VCD 波形已写入: {vcd_path}")
        print("  可用 GTKWave 等工具打开查看")


def run_demos(which: str) -> int:
    mapping = {
        "adder": demo_ripple_carry_adder,
        "counter": demo_counter,
        "shiftreg": demo_shift_register,
        "loop": demo_loop_detection,
        "register": demo_register_waveform,
    }
    if which == "all":
        for fn in mapping.values():
            fn()
    else:
        mapping[which]()
    print("\n" + "═" * 70)
    print("  演示完成")
    print("═" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
