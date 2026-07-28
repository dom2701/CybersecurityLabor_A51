########################
from typing import List


frame_number = "0101001010010100101010"
key = "1010001101011011100111000010001001111111000001001101000111101000"
########################

def str_to_bits(text: str) -> str:
    return ''.join(f'{byte:08b}' for byte in text.encode('utf-8'))

def majority(a, b, c):
    maj = (a & b) | (a & c) | (b & c)
    return maj

def clock_lfsr(reg: List[int], taps: List[int], input_bit: int = 0) -> None:
    feedback = input_bit
    for tap in taps:
        feedback ^= reg[tap]

    for i in range(len(reg) - 1, 0, -1):
        reg[i] = reg[i - 1]
    reg[0] = feedback


class A51:
    def __init__(self, key: str, frame_number: str):
        if len(key) != 64 or any(c not in '01' for c in key):
            raise ValueError('key muss ein 64-Bit-String aus 0/1 sein.')
        if len(frame_number) != 22 or any(c not in '01' for c in frame_number):
            raise ValueError('frame_number muss ein 22-Bit-String aus 0/1 sein.')

        self.key_bits = [int(b) for b in key]
        self.frame_bits = [int(b) for b in frame_number]

        self.R1 = [0] * 19
        self.R2 = [0] * 22
        self.R3 = [0] * 23

        self.R1_taps = [13, 16, 17, 18]
        self.R2_taps = [20, 21]
        self.R3_taps = [7, 20, 21, 22]

        self.R1_clk = 8
        self.R2_clk = 10
        self.R3_clk = 10

        self.R1_out = 18
        self.R2_out = 21
        self.R3_out = 22    

        self._initialize()

    def _clock_all(self, input_bit: int = 0) -> None:
        clock_lfsr(self.R1, self.R1_taps, input_bit)
        clock_lfsr(self.R2, self.R2_taps, input_bit)
        clock_lfsr(self.R3, self.R3_taps, input_bit)

    def _clock_majority(self) -> None:
        r1_clk_bit = self.R1[self.R1_clk]
        r2_clk_bit = self.R2[self.R2_clk]
        r3_clk_bit = self.R3[self.R3_clk]

        m = majority(r1_clk_bit, r2_clk_bit, r3_clk_bit)

        if r1_clk_bit == m:
            clock_lfsr(self.R1, self.R1_taps, 0)
        if r2_clk_bit == m:
            clock_lfsr(self.R2, self.R2_taps, 0)
        if r3_clk_bit == m:
            clock_lfsr(self.R3, self.R3_taps, 0)

    def _initialize(self) -> None:
        for bit in self.key_bits:
            self._clock_all(bit)

        for bit in self.frame_bits:
            self._clock_all(bit)

        for _ in range(100):
            self._clock_majority()


    def keystream(self, n_bits: int) -> str:
        out = []
        for _ in range(n_bits):
            self._clock_majority()
            bit = self.R1[self.R1_out] ^ self.R2[self.R2_out] ^ self.R3[self.R3_out]
            out.append(str(bit))
        return ''.join(out)


def bits_to_bytes(bits: str) -> bytes:
    n = len(bits) // 8
    return bytes([int(bits[i * 8:(i + 1) * 8], 2) for i in range(n)])


def encrypt_text(plaintext: str, key: str, frame_number: str) -> str:
    """Verschlüsselt einen Text mit A5/1.

    Args:
        plaintext:     Klartextstring (UTF-8)
        key:           64-Bit-Schlüssel als Binärstring
        frame_number:  22-Bit-Framenummer als Binärstring

    Returns:
        Chiffretext als Binärstring
    """
    plaintext_bits = str_to_bits(plaintext)
    cipher = A51(key, frame_number)
    ks = cipher.keystream(len(plaintext_bits))
    ciphertext_bits = ''.join(str(int(p) ^ int(k)) for p, k in zip(plaintext_bits, ks))
    return ciphertext_bits


def decrypt_text(ciphertext_bits: str, key: str, frame_number: str) -> str:
    """Entschlüsselt einen mit A5/1 verschlüsselten Binärstring.

    Args:
        ciphertext_bits: Chiffretext als Binärstring
        key:             64-Bit-Schlüssel als Binärstring
        frame_number:    22-Bit-Framenummer als Binärstring

    Returns:
        Klartextstring (UTF-8)
    """
    cipher = A51(key, frame_number)
    ks = cipher.keystream(len(ciphertext_bits))
    plaintext_bits = ''.join(str(int(c) ^ int(k)) for c, k in zip(ciphertext_bits, ks))
    return bits_to_bytes(plaintext_bits).decode('utf-8')