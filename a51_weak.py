"""
A5/1 - absichtlich geschwächte Version 
========================================================
Unterschiede zur echten A5/1:
  - R1:  8 Bit  statt 19  →  Periode max. 2^8  - 1  =     255
  - R2:  8 Bit  statt 22  →  Periode      2^8  - 1  =     255
  - R3: 10 Bit  statt 23  →  Periode      2^10 - 1  =   1 023
  - Schlüssellänge: 16 Bit statt 64 Bit  →  2^16 = 65 536 mögliche Schlüssel
  - Framenummer:     8 Bit statt 22 Bit
  - Nur 10 Aufwärmzyklen statt 100
"""

from typing import List

# Standardwerte 
frame_number_weak = "10101010"
key_weak          = "1010001101011011"


# Hilfsfunktionen

def str_to_bits(text: str) -> str:
    return ''.join(f'{byte:08b}' for byte in text.encode('utf-8'))


def majority(a: int, b: int, c: int) -> int:
    return (a & b) | (a & c) | (b & c)


def clock_lfsr(reg: List[int], taps: List[int], input_bit: int = 0) -> None:
    feedback = input_bit
    for tap in taps:
        feedback ^= reg[tap]
    for i in range(len(reg) - 1, 0, -1):
        reg[i] = reg[i - 1]
    reg[0] = feedback


def bits_to_bytes(bits: str) -> bytes:
    n = len(bits) // 8
    return bytes([int(bits[i * 8:(i + 1) * 8], 2) for i in range(n)])


# Geschwächte A5/1-Klasse

class A51Weak:
    """
      • Kurze Register (8 / 8 / 10 Bit) 
      • 16-Bit-Schlüssel 
      • 8-Bit-Framenummer
      • Nur 10 Aufwärmzyklen
    """

    def __init__(self, key: str, frame_number: str):
        if len(key) != 16 or any(c not in '01' for c in key):
            raise ValueError('key muss ein 16-Bit-String aus 0/1 sein.')
        if len(frame_number) != 8 or any(c not in '01' for c in frame_number):
            raise ValueError('frame_number muss ein 8-Bit-String aus 0/1 sein.')

        self.key_bits   = [int(b) for b in key]
        self.frame_bits = [int(b) for b in frame_number]

        # Kurze Register
        self.R1 = [0] * 8   # 8 Bit
        self.R2 = [0] * 8   # 8 Bit
        self.R3 = [0] * 10  # 10 Bit

        # Veränderte Taps
        self.R1_taps = [1, 7]
        self.R2_taps = [3, 7]
        self.R3_taps = [2, 9]

        # Taktbits 
        self.R1_clk = 3
        self.R2_clk = 3
        self.R3_clk = 4

        # Ausgabebits (MSB)
        self.R1_out = 7
        self.R2_out = 7
        self.R3_out = 9

        self._initialize()

    def _clock_all(self, input_bit: int = 0) -> None:
        clock_lfsr(self.R1, self.R1_taps, input_bit)
        clock_lfsr(self.R2, self.R2_taps, input_bit)
        clock_lfsr(self.R3, self.R3_taps, input_bit)

    def _clock_majority(self) -> None:
        r1_clk = self.R1[self.R1_clk]
        r2_clk = self.R2[self.R2_clk]
        r3_clk = self.R3[self.R3_clk]
        m = majority(r1_clk, r2_clk, r3_clk)
        if r1_clk == m:
            clock_lfsr(self.R1, self.R1_taps, 0)
        if r2_clk == m:
            clock_lfsr(self.R2, self.R2_taps, 0)
        if r3_clk == m:
            clock_lfsr(self.R3, self.R3_taps, 0)

    def _initialize(self) -> None:
        for bit in self.key_bits:
            self._clock_all(bit)
        for bit in self.frame_bits:
            self._clock_all(bit)
        # Nur 10 Aufwärmzyklen (statt 100)
        for _ in range(10):
            self._clock_majority()

    def keystream(self, n_bits: int) -> str:
        out = []
        for _ in range(n_bits):
            self._clock_majority()
            bit = self.R1[self.R1_out] ^ self.R2[self.R2_out] ^ self.R3[self.R3_out]
            out.append(str(bit))
        return ''.join(out)


# Ver-/Entschlüsselungsfunktionen 

def encrypt_text(plaintext: str, key: str, frame_number: str) -> str:
    """Verschlüsselt einen Text.

    Args:
        plaintext:     Klartextstring (UTF-8)
        key:           16-Bit-Schlüssel als Binärstring
        frame_number:   8-Bit-Framenummer als Binärstring

    Returns:
        Chiffretext als Hex-String
    """
    plaintext_bits = str_to_bits(plaintext)
    cipher = A51Weak(key, frame_number)
    ks = cipher.keystream(len(plaintext_bits))
    ciphertext_bits = ''.join(str(int(p) ^ int(k)) for p, k in zip(plaintext_bits, ks))
    return bits_to_bytes(ciphertext_bits).hex()


def decrypt_text(ciphertext_hex: str, key: str, frame_number: str) -> str:
    """Entschlüsselt einen mit der schwachen A5/1-Variante verschlüsselten Hex-String.

    Args:
        ciphertext_hex: Chiffretext als Hex-String
        key:            16-Bit-Schlüssel als Binärstring
        frame_number:    8-Bit-Framenummer als Binärstring

    Returns:
        Klartextstring (UTF-8)
    """
    ciphertext_bits = ''.join(f'{byte:08b}' for byte in bytes.fromhex(ciphertext_hex))
    cipher = A51Weak(key, frame_number)
    ks = cipher.keystream(len(ciphertext_bits))
    plaintext_bits = ''.join(str(int(c) ^ int(k)) for c, k in zip(ciphertext_bits, ks))
    return bits_to_bytes(plaintext_bits).decode('utf-8')


# Brute-Force-Demonstration 

def brute_force(ciphertext_hex: str, frame_number: str, known_prefix: str) -> str | None:
    """Durchsucht den kompletten 16-Bit-Schlüsselraum (max. 65 536 Versuche).

    Args:
        ciphertext_hex: Chiffretext als Hex-String
        frame_number:   8-Bit-Framenummer als Binärstring
        known_prefix:   Bekannter Klartextpräfix (z. B. "Hallo")

    Returns:
        Gefundener Schlüssel als Binärstring, oder None falls nicht gefunden.
    """
    prefix_bits = str_to_bits(known_prefix)
    n_bits = len(prefix_bits)
    ct_bits = ''.join(f'{byte:08b}' for byte in bytes.fromhex(ciphertext_hex))[:n_bits]

    for key_int in range(2 ** 16):
        candidate_key = f'{key_int:016b}'
        cipher = A51Weak(candidate_key, frame_number)
        ks = cipher.keystream(n_bits)
        pt_bits = ''.join(str(int(c) ^ int(k)) for c, k in zip(ct_bits, ks))
        if pt_bits == prefix_bits:
            return candidate_key

    return None
