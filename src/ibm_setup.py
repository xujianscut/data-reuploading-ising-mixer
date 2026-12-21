import os
TOKEN = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ibm_tok")).read().strip()
from qiskit_ibm_runtime import QiskitRuntimeService
ok=False
for ch in ["ibm_quantum_platform","ibm_cloud","ibm_quantum"]:
    try:
        QiskitRuntimeService.save_account(channel=ch, token=TOKEN, overwrite=True, set_as_default=True)
        svc=QiskitRuntimeService(channel=ch)
        bks=svc.backends()
        print(f"CHANNEL_OK={ch}")
        for b in bks:
            try:
                st=b.status(); print(f"  {b.name:26s} qubits={b.num_qubits:4d} pending={st.pending_jobs} op={st.operational}")
            except Exception as e:
                print(f"  {b.name}: status_err {str(e)[:40]}")
        ok=True; break
    except Exception as e:
        print(f"channel {ch} FAIL: {str(e)[:110]}")
if not ok: print("NO_CHANNEL_WORKED")
