"""
check_udp_receiver.py

Script standalone per verificare cosa arriva via UDP dal sender MediaPipe,
SENZA avviare Isaac Sim. Utile per debug mentre un training è in corso su
un'altra sessione/GPU.

Uso
---
    python check_udp_receiver.py

Richiede solo: numpy (nessuna dipendenza IsaacLab/Isaac Sim).
"""

from udp_receiver import UDPHandReceiver
import time

# Stesso HOST/PORT del tuo receiver reale.
# Se testi da locale mentre il sender gira sullo stesso PC: "0.0.0.0" va bene.
# Se il sender è su un altro PC in LAN: lascia "0.0.0.0" (accetta da qualsiasi IP).
HOST = "0.0.0.0"
PORT = 5005

PRINT_EVERY = 10  # stampa 1 pacchetto ogni N ricevuti, per non floodare il terminale


def main():
    # blocking=True qui è più comodo per un test standalone: il loop
    # aspetta il pacchetto invece di fare busy-polling.
    receiver = UDPHandReceiver(host=HOST, port=PORT, blocking=True)

    print("[CHECK] In ascolto. Muovi la mano davanti alla camera...")
    print("[CHECK] Ctrl+C per uscire.\n")

    count = 0

    try:
        while True:
            hand = receiver.receive()

            if hand is None:
                continue

            count += 1

            if count % PRINT_EVERY != 0:
                continue

            print(f"--- Pacchetto #{count} ---")
            print(f"Numero di joint ricevuti: {len(hand)}")
            print(f"Chiavi (ordine ricevuto): {list(hand.keys())}")

            # Controllo esplicito: la PRIMA chiave deve essere "palm"
            # e la SECONDA deve essere "wrist", secondo lo spec OpenXR
            # (XR_HAND_JOINT_PALM_EXT=0, XR_HAND_JOINT_WRIST_EXT=1).
            # Se l'adapter è ancora sbagliato, qui lo vedi subito.
            keys = list(hand.keys())
            first_ok = keys[0] == "palm"
            second_ok = keys[1] == "wrist"
            print(f"[CHECK] keys[0]=='palm' -> {first_ok} (trovato: '{keys[0]}')")
            print(f"[CHECK] keys[1]=='wrist' -> {second_ok} (trovato: '{keys[1]}')")

            wrist = hand.get("wrist")
            thumb_tip = hand.get("thumb_tip")
            index_tip = hand.get("index_tip")

            print(f"wrist        xyz: {wrist[:3]}")
            print(f"thumb_tip    xyz: {thumb_tip[:3]}")
            print(f"index_tip    xyz: {index_tip[:3]}")
            print()

    except KeyboardInterrupt:
        print("\n[CHECK] Interrotto dall'utente.")
    finally:
        receiver.close()


if __name__ == "__main__":
    main()