"""Check QHASim and GenericVQC against PennyLane default.qubit (forward + grads)."""
import sys, os, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pennylane as qml
from qsim import QHASim, GenericVQC
from d0_order_k_gap import QuantumAttnHead

torch.manual_seed(0)
for n, ent in [(5, "all"), (6, "ring"), (12, "all")]:
    ref = QuantumAttnHead(n, n_layers=3, entangler=ent)
    sim = QHASim(n, n_layers=3, entangler=ent)
    sd = ref.q.state_dict()
    with torch.no_grad():
        sim.enc_w.copy_(sd["enc_w"]); sim.zz_w.copy_(sd["zz_w"]); sim.rot_w.copy_(sd["rot_w"])
        sim.head.load_state_dict(ref.head.state_dict())
    print("TorchLayer init range enc_w", float(sd["enc_w"].min()), float(sd["enc_w"].max()))
    x = (torch.randint(0, 2, (7, n)) * 2 - 1).float()
    a = ref(x); b = sim(x)
    a.sum().backward(); b.sum().backward()
    ga = ref.q.zz_w.grad if hasattr(ref.q, "zz_w") else list(ref.q.parameters())[1].grad
    print(n, ent, "max|fwd diff|", float((a.double() - b.double()).abs().max()),
          "max|grad zz diff|", float((ga - sim.zz_w.grad).abs().max()))

# Generic VQC vs pennylane
n, L = 5, 2
vqc = GenericVQC(n, L, cnot="ring")
dev = qml.device("default.qubit", wires=n)
@qml.qnode(dev, interface="torch")
def circ(x):
    for l in range(L):
        for w in range(n):
            qml.RX(vqc.enc_w[l, w] * x[w], wires=w); qml.RY(vqc.ry[l, w], wires=w)
        for w in range(n):
            qml.RZ(vqc.rz[l, w], wires=w)
        for i in range(n):
            qml.CNOT(wires=[i, (i + 1) % n])
    return [qml.expval(qml.PauliZ(w)) for w in range(n)]
x = (torch.randint(0, 2, (3, n)) * 2 - 1).float()
ref = torch.stack([torch.stack(circ(xx)) for xx in x]).float()
print("VQC max|fwd diff|", float((vqc.head(ref) - vqc(x)).abs().max()))
