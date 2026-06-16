"""
逻辑电路仿真器 (Logic Circuit Simulator)
=========================================

完整实现一个门级网表仿真器，支持：
  1. 基本逻辑门 (AND, OR, NOT, XOR, NAND, NOR, XNOR, BUF)
  2. 组合电路按拓扑顺序求值
  3. 时序电路逐时钟周期仿真 (D 触发器)
  4. 组合环路检测
  5. 多位寄存器仿真
  6. 多输入变化传播

关键设计原理 (详见代码注释和文件末尾的详细说明)：
  - 组合电路：通过拓扑排序确保每个门在其所有输入确定后才计算输出
  - 时序元件：在时钟边沿统一采样并更新状态，利用触发器的"一拍延迟"打破反馈环
  - 组合环路：不存在合法拓扑序，迭代求值无法收敛，通过拓扑排序失败来检测
  - 多输入传播：设置所有输入后沿拓扑序重算所有门，自然实现正确的传播
  - 多位寄存器：多个 D 触发器共享时钟，每个时钟边沿同时更新所有位
"""

from __future__ import annotations
from collections import deque
from typing import List, Optional, Dict, Set, Tuple


X = "X"


class Signal:
    _counter = 0

    def __init__(self, name: Optional[str] = None, value: str = X):
        if name is None:
            name = f"sig_{Signal._counter}"
            Signal._counter += 1
        self.name: str = name
        self.value: str = value
        self.driven_by: Optional["Gate"] = None
        self.is_input: bool = False

    def __repr__(self):
        return f"Signal({self.name}={self.value})"


class Gate:
    """
    组合逻辑门基类。

    【组合电路按信号依赖的拓扑顺序求值】
    ─────────────────────────────────
    组合电路的求值核心问题是：一个门的输出取决于其输入，
    而输入本身可能是另一个门的输出。因此必须确定一个计算顺序，
    使得每个门在其所有输入信号都已确定之后才计算输出。

    这正是"拓扑排序"解决的问题：
    1. 构建有向图：每个门是一个节点，若门 A 的输出是门 B 的输入，则 A → B 有边
    2. 对该图做拓扑排序，得到一个线性序列
    3. 按该序列依次计算每个门的输出

    拓扑排序保证：如果 A 的输出被 B 使用，则 A 一定排在 B 前面。
    因此当计算 B 时，A 的输出已经确定，B 的输入是完备的。
    """

    def __init__(self, inputs: List[Signal], output: Signal, name: Optional[str] = None):
        self.inputs: List[Signal] = inputs
        self.output: Signal = output
        self.name: str = name or self.__class__.__name__
        if output.driven_by is not None:
            raise ValueError(
                f"Signal '{output.name}' is already driven by "
                f"'{output.driven_by.name}', cannot also be driven by '{self.name}'"
            )
        output.driven_by = self

    def evaluate(self) -> str:
        raise NotImplementedError

    def _resolve(self, val: str) -> str:
        return val if val in ("0", "1") else X


class AndGate(Gate):
    def evaluate(self) -> str:
        for s in self.inputs:
            v = self._resolve(s.value)
            if v == "0":
                self.output.value = "0"
                return "0"
        for s in self.inputs:
            if self._resolve(s.value) == X:
                self.output.value = X
                return X
        self.output.value = "1"
        return "1"


class OrGate(Gate):
    def evaluate(self) -> str:
        for s in self.inputs:
            v = self._resolve(s.value)
            if v == "1":
                self.output.value = "1"
                return "1"
        for s in self.inputs:
            if self._resolve(s.value) == X:
                self.output.value = X
                return X
        self.output.value = "0"
        return "0"


class NotGate(Gate):
    def __init__(self, inp: Signal, output: Signal, name: Optional[str] = None):
        super().__init__([inp], output, name)

    def evaluate(self) -> str:
        v = self._resolve(self.inputs[0].value)
        if v == X:
            self.output.value = X
            return X
        result = "1" if v == "0" else "0"
        self.output.value = result
        return result


class XorGate(Gate):
    def evaluate(self) -> str:
        ones = 0
        for s in self.inputs:
            v = self._resolve(s.value)
            if v == X:
                self.output.value = X
                return X
            if v == "1":
                ones += 1
        result = "1" if ones % 2 == 1 else "0"
        self.output.value = result
        return result


class NandGate(Gate):
    def evaluate(self) -> str:
        and_val = AndGate.evaluate(self)
        result = "1" if and_val == "0" else ("0" if and_val == "1" else X)
        self.output.value = result
        return result


class NorGate(Gate):
    def evaluate(self) -> str:
        or_val = OrGate.evaluate(self)
        result = "1" if or_val == "0" else ("0" if or_val == "1" else X)
        self.output.value = result
        return result


class XnorGate(Gate):
    def evaluate(self) -> str:
        xor_val = XorGate.evaluate(self)
        result = "1" if xor_val == "0" else ("0" if xor_val == "1" else X)
        self.output.value = result
        return result


class BufGate(Gate):
    def __init__(self, inp: Signal, output: Signal, name: Optional[str] = None):
        super().__init__([inp], output, name)

    def evaluate(self) -> str:
        v = self._resolve(self.inputs[0].value)
        self.output.value = v
        return v


class DFlipFlop:
    """
    D 触发器 —— 时序电路的核心记忆元件。

    【时序元件如何在时钟边沿统一更新状态从而支持反馈】
    ────────────────────────────────────────────────
    D 触发器的关键特性是"边沿触发"：
    - Q 的值只在时钟上升沿（或下降沿）时更新为 D 当前的值
    - 在时钟周期内的其他时间，Q 保持不变

    这两个特性共同使得反馈环路成为可能：
    1. "一拍延迟"打破组合环路：
       假设 Q 驱动某个组合逻辑产生 D，D 又反馈回来。
       由于 Q 只在时钟边沿才更新，在同一个时钟周期内，
       Q 是固定的，不会因为 D 的变化而立刻改变，
       因此组合逻辑可以正常求值（不存在组合环路）。
    2. "统一更新"保证一致性：
       所有触发器在同一时钟边沿同时采样 D 并更新 Q，
       这模拟了真实硬件中同步电路的行为。
       即使触发器 B 的 Q 被触发器 A 的组合逻辑使用，
       两者也在同一步完成更新，不会出现部分更新导致的不一致。

    仿真流程（每个时钟周期）：
    ① 设置外部输入信号
    ② 按拓扑序求值所有组合逻辑（此时触发器 Q 为旧值，是确定的）
    ③ 此时所有触发器的 D 端已由组合逻辑计算完毕
    ④ 在时钟上升沿，所有触发器同时将 Q 更新为 D 的当前值
    ⑤ 重复 ② 求值组合逻辑（Q 已是新值），得到稳定的输出
    """

    def __init__(self, d: Signal, q: Signal, name: Optional[str] = None,
                 reset_value: str = "0"):
        self.d: Signal = d
        self.q: Signal = q
        self.name: str = name or "DFF"
        self.reset_value: str = reset_value
        q.driven_by = self
        q.value = reset_value

    def clock_edge(self) -> str:
        new_val = self.d.value if self.d.value in ("0", "1") else self.reset_value
        self.q.value = new_val
        return new_val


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

    def get_output(self, name: str) -> str:
        return self.get_signal(name)

    def read_register(self, prefix: str, width: int) -> int:
        val = 0
        for i in range(width):
            bit_sig = self.signals.get(f"{prefix}_{i}")
            if bit_sig and bit_sig.value == "1":
                val |= (1 << i)
        return val

    def snapshot(self) -> Dict[str, str]:
        return {name: sig.value for name, sig in sorted(self.signals.items())}


class Simulator:
    """
    仿真引擎。

    ─────────────────────────────────────────────────────────────────
    【多个输入变化如何传播到输出】
    ─────────────────────────────────────────────────────────────────
    当多个输入同时变化时，仿真器需要确保所有受影响的门
    都被重新求值，且求值顺序正确。

    本仿真器采用"全量重算"策略：
    1. 设置所有输入信号的新值
    2. 按预计算的拓扑序依次求值每个组合门
    3. 由于拓扑序保证依赖在前，一次遍历即可完成所有传播

    这种方式简单且正确：
    - 不需要增量标记哪些门需要重算
    - 一次遍历 O(|Gates|) 即可完成，不会遗漏任何依赖
    - 拓扑序的正确性保证即使输入同时变化，传播也是确定性的

    另一种增量方式是事件驱动仿真（仅重算输入变化的门），
    但对于门级仿真，全量重算的简洁性和正确性更有优势。
    ─────────────────────────────────────────────────────────────────
    """

    def __init__(self, circuit: Circuit):
        self.circuit: Circuit = circuit
        self._topo_order: List[Gate] = []
        self._has_loop: bool = False
        self._loop_signals: Set[str] = set()
        self._computed: bool = False

    def _build_gate_graph(self) -> Tuple[Dict[Gate, Set[Gate]], Dict[Gate, int]]:
        """
        构建门级依赖图：
        如果门 A 的输出信号被门 B 用作输入，则 A → B 有一条边。
        D 触发器的 Q 输出也被视为驱动源。
        """
        signal_to_gates: Dict[str, List[Gate]] = {}
        for gate in self.circuit.gates:
            for inp in gate.inputs:
                signal_to_gates.setdefault(inp.name, []).append(gate)

        for dff in self.circuit.flip_flops:
            for gate in self.circuit.gates:
                if dff.q.name in [s.name for s in gate.inputs]:
                    signal_to_gates.setdefault(dff.q.name, []).append(gate)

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
                        in_degree[gate] = in_degree.get(gate, 0) + 1
                elif isinstance(source, DFlipFlop):
                    pass

        return graph, in_degree

    def _topological_sort(self) -> Tuple[List[Gate], bool, Set[str]]:
        """
        【组合环路检测】
        ─────────────────
        对组合门图做 Kahn 算法拓扑排序：
        - 若排序后所有门都被访问 → 无环路，得到合法求值顺序
        - 若存在未被访问的门 → 存在组合环路

        【纯组合电路中若存在环路为何无法稳定求值】
        ────────────────────────────────────────────
        考虑最简单的组合环路：一个反相器 NOT，其输出反馈到自己的输入。
        假设当前值为 0 → NOT 输出 1 → 1 反馈回输入 → NOT 输出 0 →
        0 反馈回输入 → NOT 输出 1 → … 无限振荡，永远无法稳定。

        更一般地，组合环路上的信号满足一组联立方程。
        例如 NOT 环路：x = NOT(x)，即 x = 1-x，即 2x = 1，x = 0.5。
        在布尔代数中无解——不存在一个布尔值使得 x = NOT(x)。

        从仿真角度看：
        - 拓扑排序要求图是无环 DAG，环路使排序不可能完成
        - 迭代求值法中，环路导致信号在 0/1 间反复跳变（振荡）
          或者在不同初始值下收敛到不同结果（非确定性）

        因此组合环路在数字电路设计中是错误的，必须被检测和消除。
        真实的反馈必须通过时序元件（触发器）来"打断"。
        """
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
            visited_names = {g.output.name for g in order}
            for gate in self.circuit.gates:
                if gate not in order:
                    loop_signals.add(gate.output.name)
                    for inp in gate.inputs:
                        loop_signals.add(inp.name)

        return order, has_loop, loop_signals

    def analyze(self) -> Tuple[bool, Set[str]]:
        """
        分析电路：计算拓扑序，检测组合环路。
        必须在仿真前调用。
        """
        self._topo_order, self._has_loop, self._loop_signals = self._topological_sort()
        self._computed = True

        if self._has_loop:
            print(f"[ERROR] 检测到组合环路！涉及信号: {sorted(self._loop_signals)}")
            print("  组合环路意味着存在信号的值循环依赖，无法确定稳定的求值顺序。")
            print("  若需要反馈，请使用 D 触发器等时序元件打断组合路径。")
        else:
            print(f"[OK] 电路分析通过，无组合环路。")
            print(f"  组合门拓扑序: {' -> '.join(g.name for g in self._topo_order)}")

        return self._has_loop, self._loop_signals

    def evaluate_combinational(self):
        """
        按拓扑序求值所有组合门。

        【拓扑排序求值的过程】
        每个门按拓扑序依次执行 evaluate()：
        - 读取输入信号的当前值（已由拓扑序保证在前面计算过）
        - 计算逻辑结果
        - 写入输出信号

        由于拓扑排序保证依赖关系，一次遍历即可完成所有门的求值，
        每个门恰好被计算一次，时间复杂度 O(|Gates|)。
        """
        if not self._computed:
            self.analyze()
        if self._has_loop:
            raise RuntimeError(
                f"存在组合环路，无法求值。涉及信号: {sorted(self._loop_signals)}"
            )
        for gate in self._topo_order:
            gate.evaluate()

    def clock_step(self) -> Dict[str, str]:
        """
        执行一个完整的时钟周期仿真。

        【时序电路逐时钟周期仿真的完整流程】
        ─────────────────────────────────────
        每个时钟周期分为两个阶段：

        阶段1（时钟边沿前，组合求值）：
          按拓扑序求值所有组合门。此时触发器 Q 保持上一周期的值，
          组合逻辑根据 Q（旧值）和外部输入计算出所有中间信号和触发器 D 端的值。

        阶段2（时钟上升沿，状态更新）：
          所有触发器同时将 Q 更新为 D 的当前值。
          这模拟了真实硬件中边沿触发同步电路的行为。

        阶段3（时钟边沿后，组合求值）：
          再次按拓扑序求值所有组合门。此时 Q 已是新值，
          组合逻辑计算出基于新状态的输出。

        返回时钟边沿后的信号快照。
        """
        self.evaluate_combinational()

        for dff in self.circuit.flip_flops:
            dff.clock_edge()

        self.evaluate_combinational()

        return self.circuit.snapshot()

    def run(self, cycles: int, input_sequence: Optional[List[Dict[str, str]]] = None,
            verbose: bool = True) -> List[Dict[str, str]]:
        """
        运行多周期仿真。

        参数：
          cycles: 时钟周期数
          input_sequence: 每个周期的输入赋值列表（长度应 ≤ cycles）
          verbose: 是否打印每周期状态

        【多位触发器构成的寄存器在连续时钟下的状态演变】
        ─────────────────────────────────────────────────
        一个 N 位寄存器由 N 个独立的 D 触发器构成，
        每个触发器负责 1 位（第 i 位触发器的 Q_i 表示寄存器的第 i 位）。

        所有触发器共享同一时钟信号。在每个时钟上升沿：
        - 第 i 位触发器将 Q_i 更新为 D_i 的当前值
        - 由于所有触发器在同一时刻更新，寄存器整体"原子地"变化

        例如一个 4 位计数器（初始 0000）：
          周期 0: Q = 0000 (0)  →  组合逻辑算出 D = 0001 (1)
          周期 1: Q = 0001 (1)  →  组合逻辑算出 D = 0010 (2)
          周期 2: Q = 0010 (2)  →  组合逻辑算出 D = 0011 (3)
          ...
          周期 15: Q = 1111 (15) → 组合逻辑算出 D = 0000 (0)  (溢出回绕)

        这体现了同步时序电路的核心优势：
        状态在每个时钟边沿确定性地转移，不受门延迟影响。
        """
        if not self._computed:
            self.analyze()
        if self._has_loop:
            raise RuntimeError("存在组合环路，无法仿真")

        history: List[Dict[str, str]] = []

        if verbose:
            print(f"\n{'='*60}")
            print(f" 开始仿真: {self.circuit.name}  ({cycles} 周期)")
            print(f"{'='*60}")

        for cycle in range(cycles):
            if input_sequence and cycle < len(input_sequence):
                self.circuit.set_inputs(input_sequence[cycle])

            snapshot = self.clock_step()
            history.append(snapshot)

            if verbose:
                reg_vals = {}
                for dff in self.circuit.flip_flops:
                    reg_vals[dff.q.name] = dff.q.value
                out_vals = {s.name: s.value for s in self.circuit.output_signals}
                parts = [f"周期{cycle:3d}:"]
                if reg_vals:
                    parts.append(f"  寄存器={reg_vals}")
                if out_vals:
                    parts.append(f"  输出={out_vals}")
                print(" ".join(parts))

        if verbose:
            print(f"{'='*60}")
            print(f" 仿真完成")
            print(f"{'='*60}")

        return history


# ════════════════════════════════════════════════════════════════════
#  示例电路构建工具
# ════════════════════════════════════════════════════════════════════

def build_half_adder(circuit: Circuit, a: Signal, b: Signal,
                    sum_out: Signal, carry_out: Signal):
    """半加器: sum = a XOR b, carry = a AND b"""
    circuit.add_gate(XorGate([a, b], sum_out, name="HA_XOR"))
    circuit.add_gate(AndGate([a, b], carry_out, name="HA_AND"))


def build_full_adder(circuit: Circuit, a: Signal, b: Signal, cin: Signal,
                     sum_out: Signal, cout: Signal):
    """全加器: 使用两个半加器 + 一个 OR 门"""
    s1 = circuit.add_signal(f"fa_s1_{a.name}_{b.name}")
    c1 = circuit.add_signal(f"fa_c1_{a.name}_{b.name}")
    c2 = circuit.add_signal(f"fa_c2_{a.name}_{b.name}")

    build_half_adder(circuit, a, b, s1, c1)
    build_half_adder(circuit, s1, cin, sum_out, c2)
    circuit.add_gate(OrGate([c1, c2], cout, name="FA_OR"))


def build_ripple_carry_adder(width: int = 4) -> Tuple[Circuit, List[Signal], List[Signal]]:
    """
    构建 N 位行波进位加法器 (Ripple-Carry Adder)。

    结构：N 个全加器串联，低位的进位输出连接到高位的进位输入。
    这是一个纯组合电路示例，演示：
    - 多级组合逻辑的拓扑排序求值
    - 信号依赖链的自动传播
    """
    circuit = Circuit(name=f"RCA{width}")

    a_bits = [circuit.add_input(f"a_{i}") for i in range(width)]
    b_bits = [circuit.add_input(f"b_{i}") for i in range(width)]
    s_bits = [circuit.add_output(f"s_{i}") for i in range(width)]
    c_in = circuit.add_signal("cin")
    c_in.value = "0"

    carry = c_in
    for i in range(width):
        c_out = circuit.add_output(f"c_{i}") if i == width - 1 else circuit.add_signal(f"c_{i}")
        build_full_adder(circuit, a_bits[i], b_bits[i], carry, s_bits[i], c_out)
        carry = c_out

    return circuit, a_bits, b_bits


def build_counter(width: int = 4) -> Circuit:
    """
    构建 N 位同步计数器。

    结构：每个位由一个 D 触发器和递增逻辑构成。
    第 i 位翻转条件：所有低位都为 1（即进位链全为 1）。

    这是一个时序电路示例，演示：
    - 触发器如何打断反馈环路，使递增逻辑的组合路径无环
    - 每个时钟边沿寄存器整体更新
    - 多位寄存器在连续时钟下的状态演变
    """
    circuit = Circuit(name=f"Counter{width}")

    q_bits = []
    d_bits = []
    for i in range(width):
        d = circuit.add_signal(f"d_{i}")
        q = circuit.add_signal(f"q_{i}")
        circuit.add_output(f"q_{i}")
        dff = DFlipFlop(d, q, name=f"DFF_{i}", reset_value="0")
        circuit.add_flip_flop(dff)
        d_bits.append(d)
        q_bits.append(q)

    for i in range(width):
        if i == 0:
            circuit.add_gate(NotGate(q_bits[0], d_bits[0], name=f"INV_0"))
        else:
            carry_name = f"carry_{i}"
            carry_sig = circuit.add_signal(carry_name)
            if i == 1:
                circuit.add_gate(AndGate([q_bits[0]], carry_sig, name=f"AND_carry_1"))
            else:
                prev_carry = circuit.signals[f"carry_{i - 1}"]
                circuit.add_gate(AndGate([prev_carry, q_bits[i - 1]], carry_sig, name=f"AND_carry_{i}"))
            circuit.add_gate(XorGate([q_bits[i], carry_sig], d_bits[i], name=f"XOR_{i}"))

    return circuit


def build_loop_example() -> Circuit:
    """
    构建一个包含组合环路的错误电路（两个 NOT 门首尾相连）。
    用于演示组合环路的检测。
    """
    circuit = Circuit(name="CombinationalLoop")

    a = circuit.add_signal("a")
    b = circuit.add_signal("b")

    circuit.add_gate(NotGate(a, b, name="NOT1"))
    circuit.add_gate(NotGate(b, a, name="NOT2"))

    return circuit


def int_to_bits(value: int, width: int) -> Dict[str, str]:
    """将整数转换为位信号字典"""
    result = {}
    for i in range(width):
        result[f"_{i}"] = "1" if (value >> i) & 1 else "0"
    return result


def bits_to_int(snapshot: Dict[str, str], prefix: str, width: int) -> int:
    """从信号快照中提取多位整数值"""
    val = 0
    for i in range(width):
        key = f"{prefix}_{i}"
        if key in snapshot and snapshot[key] == "1":
            val |= (1 << i)
    return val


# ════════════════════════════════════════════════════════════════════
#  主程序：运行示例
# ════════════════════════════════════════════════════════════════════

def demo_ripple_carry_adder():
    """演示 1：4 位行波进位加法器（纯组合电路）"""
    print("\n" + "═" * 70)
    print("  演示 1：4 位行波进位加法器（纯组合电路，拓扑排序求值）")
    print("═" * 70)

    width = 4
    circuit, a_bits, b_bits = build_ripple_carry_adder(width)
    sim = Simulator(circuit)
    sim.analyze()

    test_cases = [
        (3, 5), (7, 8), (15, 1), (0, 0), (9, 6),
    ]

    print(f"\n{'a':>6} + {'b':>6} = {'sum':>6}  (carry={ 'carry' })")
    print("-" * 40)

    for a_val, b_val in test_cases:
        a_dict = {f"a_{i}": "1" if (a_val >> i) & 1 else "0" for i in range(width)}
        b_dict = {f"b_{i}": "1" if (b_val >> i) & 1 else "0" for i in range(width)}
        circuit.set_inputs({**a_dict, **b_dict})

        sim.evaluate_combinational()

        s_val = bits_to_int(circuit.snapshot(), "s", width)
        c_val = circuit.get_signal(f"c_{width - 1}")
        total = s_val + (int(c_val) << width) if c_val in ("0", "1") else s_val
        print(f"  {a_val:>4} + {b_val:>4} = {total:>4}  (carry={c_val})")

    print("\n  求值原理：仿真器对组合门做拓扑排序，确保每个门在其所有")
    print("  输入确定后才计算输出。行波进位链中，低位全加器排在高位")
    print("  之前，进位信号沿拓扑序自然传播。")


def demo_counter():
    """演示 2：4 位同步计数器（时序电路，逐周期仿真）"""
    print("\n" + "═" * 70)
    print("  演示 2：4 位同步计数器（时序电路，D 触发器逐周期仿真）")
    print("═" * 70)

    width = 4
    circuit = build_counter(width)
    sim = Simulator(circuit)
    sim.analyze()

    print(f"\n  初始状态: Q = {bits_to_int(circuit.snapshot(), 'q', width)}")

    print("\n  寄存器状态演变（每位 D 触发器在时钟边沿同时更新）：")
    print(f"  {'周期':>4} | {'Q[3:0]':>8} | {'十进制':>6}")
    print("  " + "-" * 28)

    for cycle in range(20):
        snapshot = sim.clock_step()
        q_val = bits_to_int(snapshot, "q", width)
        q_bin = format(q_val, f'0{width}b')
        print(f"  {cycle + 1:>4} | {q_bin:>8} | {q_val:>6}")

    print(f"\n  每个时钟上升沿：所有 4 个 D 触发器同时将 Q 更新为 D，")
    print(f"  寄存器整体原子地递增。计数器从 0 计到 15 后回绕到 0。")


def demo_multi_input_propagation():
    """演示 3：多输入同时变化的传播"""
    print("\n" + "═" * 70)
    print("  演示 3：多输入同时变化的传播")
    print("═" * 70)

    width = 4
    circuit, a_bits, b_bits = build_ripple_carry_adder(width)
    sim = Simulator(circuit)
    sim.analyze()

    print("\n  当 a 和 b 的所有位同时改变时，仿真器一次性设置所有输入，")
    print("  然后沿拓扑序重算所有门，自然实现正确的多输入传播。")
    print()

    test_cases = [
        ({f"a_{i}": "0" for i in range(width)},
         {f"b_{i}": "0" for i in range(width)}, "a=0, b=0"),
        ({f"a_{i}": "1" if i == 0 else "0" for i in range(width)},
         {f"b_{i}": "1" if i == 0 else "0" for i in range(width)}, "a=1, b=1"),
        ({f"a_{i}": "1" for i in range(width)},
         {f"b_{i}": "1" for i in range(width)}, "a=15, b=15"),
        ({f"a_{i}": "1" if (5 >> i) & 1 else "0" for i in range(width)},
         {f"b_{i}": "1" if (10 >> i) & 1 else "0" for i in range(width)}, "a=5, b=10"),
    ]

    for a_dict, b_dict, desc in test_cases:
        circuit.set_inputs({**a_dict, **b_dict})
        sim.evaluate_combinational()
        s_val = bits_to_int(circuit.snapshot(), "s", width)
        c_val = circuit.get_signal(f"c_{width - 1}")
        a_val = bits_to_int(circuit.snapshot(), "a", width)
        b_val = bits_to_int(circuit.snapshot(), "b", width)
        print(f"  {desc:>14} → sum={s_val}, carry={c_val}")

    print("\n  不论多少个输入同时变化，拓扑排序一次遍历即可完成传播，")
    print("  不需要增量标记或多次迭代。")


def demo_loop_detection():
    """演示 4：组合环路检测"""
    print("\n" + "═" * 70)
    print("  演示 4：组合环路检测")
    print("═" * 70)

    circuit = build_loop_example()
    sim = Simulator(circuit)
    has_loop, loop_sigs = sim.analyze()

    print(f"\n  电路结构：两个 NOT 门首尾相连 (a → NOT → b → NOT → a)")
    print(f"  检测结果：{'存在环路' if has_loop else '无环路'}")
    print(f"  涉及信号: {sorted(loop_sigs)}")
    print()
    print("  为什么组合环路无法稳定求值：")
    print("  ┌─────────────────────────────────────────────────────┐")
    print("  │ 假设 a=0 → NOT → b=1 → NOT → a=0 ✓ 看似一致     │")
    print("  │ 但若 a=1 → NOT → b=0 → NOT → a=1 ✓ 也一致       │")
    print("  │ 两个解互相矛盾，不存在唯一稳定值！                   │")
    print("  │                                                      │")
    print("  │ 更糟的是环形振荡器：如果考虑门延迟，                 │")
    print("  │ a=0 → b=1 → a=0 → b=1 → ... 无限振荡              │")
    print("  │ 永远无法收敛到一个稳定状态。                         │")
    print("  └─────────────────────────────────────────────────────┘")
    print()
    print("  检测方法：对组合门的依赖图做拓扑排序 (Kahn 算法)。")
    print("  如果排序后仍有门未被访问，说明这些门之间存在循环依赖，")
    print("  即存在组合环路。正常电路中反馈必须通过 D 触发器打断。")

    try:
        sim.evaluate_combinational()
    except RuntimeError as e:
        print(f"\n  尝试求值时报错: {e}")
        print("  这证明了组合环路确实无法求值。")


def demo_register_evolution():
    """演示 5：多位寄存器在连续时钟下的状态演变"""
    print("\n" + "═" * 70)
    print("  演示 5：4 位寄存器（加载使能）的连续时钟仿真")
    print("═" * 70)

    circuit = Circuit(name="Register4_with_Load")

    d_bits = []
    q_bits = []
    for i in range(4):
        d_in = circuit.add_input(f"d_in_{i}")
        d = circuit.add_signal(f"d_{i}")
        q = circuit.add_signal(f"q_{i}")
        circuit.add_output(f"q_{i}")
        dff = DFlipFlop(d, q, name=f"DFF_{i}", reset_value="0")
        circuit.add_flip_flop(dff)
        d_bits.append(d)
        q_bits.append(q)

    load = circuit.add_input("load")

    for i in range(4):
        d_in = circuit.signals[f"d_in_{i}"]
        mux_out = circuit.add_signal(f"mux_{i}")
        circuit.add_gate(OrGate([
            circuit.add_signal(f"mux_a_{i}"),
            circuit.add_signal(f"mux_b_{i}")
        ], mux_out, name=f"MUX_OR_{i}"))

    circuit.gates.clear()
    circuit.signals = {k: v for k, v in circuit.signals.items()
                       if not k.startswith("mux_")}

    d_bits.clear()
    for i in range(4):
        d_in = circuit.signals[f"d_in_{i}"]
        q = circuit.signals[f"q_{i}"]
        load = circuit.signals["load"]
        d = circuit.signals[f"d_{i}"]

        sel_d = circuit.add_signal(f"sel_d_{i}")
        sel_q = circuit.add_signal(f"sel_q_{i}")
        not_load = circuit.add_signal(f"not_load_{i}")

        circuit.add_gate(AndGate([d_in, load], sel_d, name=f"AND_d_{i}"))
        circuit.add_gate(NotGate(load, not_load, name=f"NOT_load_{i}"))
        circuit.add_gate(AndGate([q, not_load], sel_q, name=f"AND_q_{i}"))
        circuit.add_gate(OrGate([sel_d, sel_q], d, name=f"MUX_{i}"))

    sim = Simulator(circuit)
    sim.analyze()

    print("\n  寄存器带加载使能：load=1 时加载 d_in，load=0 时保持当前值")
    print(f"  {'周期':>4} | {'load':>4} | {'d_in':>6} | {'Q':>6} | 说明")
    print("  " + "-" * 50)

    sequence = [
        (1, 5, "加载 5"),
        (0, 9, "保持（不加载）"),
        (0, 9, "保持"),
        (1, 9, "加载 9"),
        (1, 15, "加载 15"),
        (0, 0, "保持"),
        (1, 0, "加载 0"),
        (0, 7, "保持"),
        (1, 7, "加载 7"),
        (0, 3, "保持"),
    ]

    for cycle, (load_val, d_in_val, desc) in enumerate(sequence):
        circuit.set_input("load", str(load_val))
        for i in range(4):
            circuit.set_input(f"d_in_{i}", "1" if (d_in_val >> i) & 1 else "0")

        snapshot = sim.clock_step()
        q_val = bits_to_int(snapshot, "q", 4)
        q_bin = format(q_val, "04b")
        d_bin = format(d_in_val, "04b")

        print(f"  {cycle + 1:>4} | {load_val:>4} | {d_bin:>6} | {q_bin:>6} | {desc}")

    print()
    print("  关键观察：所有 4 个 D 触发器在同一时钟边沿同时更新，")
    print("  寄存器值是原子变化的。load=0 时，MUX 选择 Q 反馈回 D，")
    print("  此时 Q->D->Q 形成'保持'路径，但通过触发器的一拍延迟")
    print("  打断了组合环路，因此是合法的时序反馈。")


if __name__ == "__main__":
    demo_ripple_carry_adder()
    demo_counter()
    demo_multi_input_propagation()
    demo_loop_detection()
    demo_register_evolution()

    print("\n" + "═" * 70)
    print("  全部演示完成")
    print("═" * 70)
