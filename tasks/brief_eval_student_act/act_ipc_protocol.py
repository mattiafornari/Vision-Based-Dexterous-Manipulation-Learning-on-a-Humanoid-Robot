"""act_ipc_protocol.py — protocollo IPC minimale fra
`evaluate_act_rollout_client.py` (env IsaacLab, niente lerobot) e
`act_server_dinov3.py` (env lerobot_eval, ha lerobot).

Nessuna dipendenza da lerobot o isaaclab: solo `socket` + `numpy` + `struct`,
quindi questo file è identico e importabile così com'è in ENTRAMBI gli env —
copialo in entrambe le cartelle, o mettilo in un percorso comune e aggiungilo
a PYTHONPATH in entrambi i terminali.

Trasporta array numpy via `.npz` (binario, stabile fra versioni numpy per
dtype semplici come uint8/float32), non pickle: pickle di oggetti
numpy/torch può differire in modo sottile fra versioni di libreria diverse
nei due interpreti — con .npz si evita la domanda del tutto.

Framing: 8 byte big-endian (lunghezza payload) + payload (blob .npz).
Connessione singola, sincrona, un messaggio alla volta.
"""
from __future__ import annotations

import io
import socket
import struct

import numpy as np

_LEN_FMT = ">Q"  # unsigned long long, 8 byte


def send_msg(sock: socket.socket, **arrays: np.ndarray) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    payload = buf.getvalue()
    sock.sendall(struct.pack(_LEN_FMT, len(payload)))
    sock.sendall(payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError(
                "Connessione chiusa dall'altro lato mentre si leggeva un messaggio "
                f"({remaining} byte mancanti su {n})."
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_msg(sock: socket.socket) -> dict[str, np.ndarray]:
    header = _recv_exact(sock, 8)
    (length,) = struct.unpack(_LEN_FMT, header)
    payload = _recv_exact(sock, length)
    with np.load(io.BytesIO(payload)) as npz:
        return {k: npz[k] for k in npz.files}