"""
udp_receiver.py

Ricezione UDP dei landmark OpenXR provenienti dal sender MediaPipe.

Formato atteso
--------------
OrderedDict[str, np.ndarray]

Ogni joint contiene:

[x, y, z, qw, qx, qy, qz]

Il receiver NON esegue alcuna elaborazione.
Si limita a ricevere e decodificare il pacchetto.
"""

from __future__ import annotations

import json
import socket
from collections import OrderedDict
from typing import Optional

import numpy as np


class UDPHandReceiver:
    """
    Ricevitore UDP per i landmark della mano.

    Esempio
    -------
    receiver = UDPHandReceiver()

    while True:
        hand = receiver.receive()
        if hand is not None:
            ...
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5005,
        buffer_size: int = 65535,
        blocking: bool = False,
    ):
        self.host = host
        self.port = port
        self.buffer_size = buffer_size

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((host, port))
        self.socket.setblocking(blocking)
        
        self.new_calibration_request = False

        print(f"[UDP] Listening on {host}:{port}")

    @staticmethod
    def decode(data: bytes) -> OrderedDict[str, np.ndarray]:
        """
        Converte il JSON ricevuto nell'OrderedDict originale.
        """

        plain = json.loads(data.decode("utf-8"))

        return OrderedDict(
            (
                name,
                np.asarray(value, dtype=np.float32),
            )
            for name, value in plain.items()
        )

    def receive(self) -> Optional[OrderedDict[str, np.ndarray]]:
        """
        Riceve un pacchetto.

        Returns
        -------
        OrderedDict
            Landmark della mano.

        None
            Nessun pacchetto disponibile.
        """

        try:

            data, _ = self.socket.recvfrom(self.buffer_size)
            
            #decoded_data = self.decode(data)
            
            packet = self.decode(data)

            return packet

        except BlockingIOError:
            return None

        except Exception as e:
            print(f"[UDP] {e}")
            return None

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()