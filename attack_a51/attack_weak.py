"""
============================================================================
Guess-and-Determine-Angriff auf die geschwächte A5/1-Variante (A51Weak)
============================================================================
Didaktische Implementierung des Angriffs von Shah & Mahalanobis (2014),
angepasst an die Lehrvariante in `../a51_weak.py`.

Registerparameter (aus a51_weak.py):
    R1:  8 Bit,  CB = 3,  MSB = 7,  Taps = [1, 7]
    R2:  8 Bit,  CB = 3,  MSB = 7,  Taps = [3, 7]  
    R3: 10 Bit,  CB = 4,  MSB = 9,  Taps = [2, 9]   

R2's Taps liegen in {CB, MSB} → keine Spezial-Tap-Verzweigung nötig.
R3 hat einen Tap bei Position 2 unterhalb des CB (wie Original-A5/1: Tap 7
< CB=10) → muss vor dem Takten per Branch bestimmt werden.

Idee des Angriffs (vgl. Shah & Mahalanobis, Abschnitt 4):
    1.  R1 wird vollständig geraten  →  2^8 = 256 Versuche.
    2.  R2 und R3 werden aus dem bekannten Schlüsselstrom KS Bit für Bit
        bestimmt; dabei verzweigt der Algorithmus bei jeder Vakanz, bringt
        aber durch die Gleichungen pro Runde eine Reduktion um 50% ein.

    Equation (1):  KS[i]  =  R1[MSB] ⊕ R2[MSB] ⊕ R3[MSB]
    Equation (2):  KS[i+1] (für Lookahead) verknüpft R2[MSB-1] und R3[MSB-1].

Algorithmus (eine Runde):
    Phase 1  – setze R2[MSB], R3[MSB] aus KS[i] (Equation 1).
    Phase 2  – verzweige R2[CB], R3[CB]; bestimme R2[MSB-1] und/oder
               R3[MSB-1] über KS[i+1] (Equation 2/3); verzweige R3[2]
               (Low-Tap, < CB).  R2 braucht keinen weiteren Branch, da
               seine Taps {3, 8} = {CB, MSB} sind.
    Clock    – Mehrheitsentscheid über die jetzt bekannten CB-Bits taktet
               die Register.

Terminiert wird, sobald R2 mindestens 5-mal und R3 mindestens 5-mal
getaktet wurden (MSB − CB der jeweiligen Register).  In diesem Moment
sind die internen Bits vollständig fixiert.

Verifikation:  Für jeden vollständigen Kandidaten wird A5/1 vorwärts
simuliert und mit weiteren KS-Bits abgeglichen.
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from a51_weak import A51Weak, str_to_bits, bits_to_bytes  # noqa: E402


# ---------------------------------------------------------------------------
# Registerparameter  (passend zu A51Weak)
# ---------------------------------------------------------------------------
R1_SIZE, R1_CB, R1_MSB = 8, 3, 7
R2_SIZE, R2_CB, R2_MSB = 8, 3, 7
R3_SIZE, R3_CB, R3_MSB = 10, 4, 9

R1_TAPS = [1, 7]
R2_TAPS = [3, 7]        
R3_TAPS = [2, 9]       

# Bit unmittelbar unterhalb des MSB ("Lookahead-Bit"): wird beim nächsten
# Clock zum neuen MSB.
R2_PREMSB = R2_MSB - 1   # 6
R3_PREMSB = R3_MSB - 1   # 8

# "Special-Tap" von R3: Tap-Stelle unterhalb des CB.  Muss vor dem Takten
# bekannt sein, sonst lässt sich das Feedback nicht berechnen.
# Entspricht dem Tap 7 < CB=10 in der originalen A5/1 Chiffre.
R3_LOWTAP = 2

# Mindestanzahl Clocks, ab denen R2 bzw. R3 vollständig fixiert sind - entspricht MSB − CB
R2_REQUIRED_CLOCKS = R2_MSB - R2_CB   # 5
R3_REQUIRED_CLOCKS = R3_MSB - R3_CB   # 5


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------
def majority(a: int, b: int, c: int) -> int:
    """Mehrheitsfunktion über drei Bits."""
    return (a & b) | (a & c) | (b & c)


def _clock_lfsr_inplace(reg: List[Optional[int]], taps: List[int]) -> None:
    """Taktet ein LFSR (Schieberegister) in-place; benötigt alle Tap-Bits."""
    fb = 0
    for t in taps:
        if reg[t] is None:
            raise ValueError(f"Tap-Bit reg[{t}] ist unbestimmt; kann nicht takten.")
        fb ^= reg[t]
    for i in range(len(reg) - 1, 0, -1):
        reg[i] = reg[i - 1]
    reg[0] = fb


# ---------------------------------------------------------------------------
# Zustands-Kandidat: partiell gefüllter A5/1-Zustand
# ---------------------------------------------------------------------------
class StateCandidate:
    """Zustandskandidat während der Determination-Phase.

    Die Felder ``R1``, ``R2``, ``R3`` enthalten den AKTUELLEN Zustand
    (er entwickelt sich durch das Takten mit), wobei jedes Bit entweder
    ``0``, ``1`` oder ``None`` (= noch nicht bestimmt) ist.

    ``t2`` und ``t3`` zählen, wie oft R2 bzw. R3 bereits getaktet wurden.
    """

    __slots__ = ("R1", "R2", "R3", "t2", "t3", "termination_round")

    def __init__(self, R1_bits: List[int]):
        if len(R1_bits) != R1_SIZE:
            raise ValueError(f"R1 muss {R1_SIZE} Bit haben.")
        self.R1: List[int] = [int(b) for b in R1_bits]
        self.R2: List[Optional[int]] = [None] * R2_SIZE
        self.R3: List[Optional[int]] = [None] * R3_SIZE
        self.t2: int = 0
        self.t3: int = 0
        # Wird beim Terminieren gesetzt – gibt an, in welcher Runde der
        # Kandidat vollständig war (für die spätere Verifikation).
        self.termination_round: Optional[int] = None

    def clone(self) -> "StateCandidate":
        cp = StateCandidate.__new__(StateCandidate)
        cp.R1 = list(self.R1)
        cp.R2 = list(self.R2)
        cp.R3 = list(self.R3)
        cp.t2 = self.t2
        cp.t3 = self.t3
        cp.termination_round = self.termination_round
        return cp

    def is_complete(self) -> bool:
        return (None not in self.R2) and (None not in self.R3)

    def fmt(self) -> str:
        def s(r):
            return "".join("?" if b is None else str(b) for b in r)
        return (f"R1={s(self.R1)}  R2={s(self.R2)}  R3={s(self.R3)}  "
                f"t2={self.t2} t3={self.t3}")

    def __repr__(self) -> str:
        return f"<StateCandidate {self.fmt()}>"


# ---------------------------------------------------------------------------
# Hilfsroutinen zum Verzweigen / Constraint-Anwenden
# ---------------------------------------------------------------------------
def _branch_bit(state: StateCandidate, reg_name: str, idx: int
                ) -> List[StateCandidate]:
    """Falls reg[idx] None ist: verzweige in 2 Kandidaten (Bit = 0 und 1)."""
    reg = getattr(state, reg_name)
    if reg[idx] is not None:
        return [state]
    s0 = state.clone()
    getattr(s0, reg_name)[idx] = 0
    s1 = state
    getattr(s1, reg_name)[idx] = 1
    return [s0, s1]


def _constrain_one(state: StateCandidate, reg_name: str,
                   idx: int, value: int) -> List[StateCandidate]:
    """Wendet reg[idx] = value an (oder prüft Konsistenz)."""
    reg = getattr(state, reg_name)
    if reg[idx] is None:
        reg[idx] = value
        return [state]
    if reg[idx] != value:
        return []
    return [state]


def _constrain_xor(state: StateCandidate,
                   reg_a: str, idx_a: int,
                   reg_b: str, idx_b: int,
                   target: int) -> List[StateCandidate]:
    """Wendet R_a[idx_a] ⊕ R_b[idx_b] = target an (mit Verzweigung)."""
    va = getattr(state, reg_a)[idx_a]
    vb = getattr(state, reg_b)[idx_b]
    if va is not None and vb is not None:
        if (va ^ vb) != target:
            return []
        return [state]
    if va is not None:
        getattr(state, reg_b)[idx_b] = va ^ target
        return [state]
    if vb is not None:
        getattr(state, reg_a)[idx_a] = vb ^ target
        return [state]
    # beide frei  →  2 valide Kombinationen
    s0 = state.clone()
    getattr(s0, reg_a)[idx_a] = 0
    getattr(s0, reg_b)[idx_b] = target
    s1 = state
    getattr(s1, reg_a)[idx_a] = 1
    getattr(s1, reg_b)[idx_b] = target ^ 1
    return [s0, s1]


# ---------------------------------------------------------------------------
# Processing-Phase 1:  KS[i] = R1[MSB] ⊕ R2[MSB] ⊕ R3[MSB]
# ---------------------------------------------------------------------------
def processing_phase1(state: StateCandidate, ks_bit: int
                      ) -> List[StateCandidate]:
    """Bestimmt die MSBs von R2 und R3 aus Equation (1).

    Vier Fälle (vgl. Fig. 2 im Paper):
      A)  Beide MSBs gefüllt   →  Konsistenzcheck.
      B)  Nur R2[MSB] gefüllt  →  R3[MSB] eindeutig bestimmt.
      C)  Nur R3[MSB] gefüllt  →  R2[MSB] eindeutig bestimmt.
      D)  Beide frei           →  2 valide Kombinationen.
    """
    r1m = state.R1[R1_MSB]
    r2m = state.R2[R2_MSB]
    r3m = state.R3[R3_MSB]

    # Fall A
    if r2m is not None and r3m is not None:
        if (r1m ^ r2m ^ r3m) != ks_bit:
            return []
        return [state]

    # Fall B
    if r2m is not None:
        state.R3[R3_MSB] = r1m ^ r2m ^ ks_bit
        return [state]

    # Fall C
    if r3m is not None:
        state.R2[R2_MSB] = r1m ^ r3m ^ ks_bit
        return [state]

    # Fall D
    target = r1m ^ ks_bit          # = R2[MSB] ⊕ R3[MSB]
    s0 = state.clone()
    s0.R2[R2_MSB] = 0
    s0.R3[R3_MSB] = target
    s1 = state
    s1.R2[R2_MSB] = 1
    s1.R3[R3_MSB] = target ^ 1
    return [s0, s1]


# ---------------------------------------------------------------------------
# Processing-Phase 2: CB-Bits, MSB-1-Bits, Spezial-Taps
# ---------------------------------------------------------------------------
def processing_phase2(state: StateCandidate,
                      ks_next: Optional[int]) -> List[StateCandidate]:
    """Schritt 2 der Determination-Phase (vgl. Fig. 3 im Paper).

    Bestimmt:
      - R2[CB] und R3[CB]               (durch Aufzweigen falls leer),
      - R2[MSB-1] und/oder R3[MSB-1]    über Lookahead-Equation mit KS[i+1],
      - R3[LOWTAP=2]                     (Tap unterhalb CB; in der originalen
                                          A5/1 ist das R3[7] < CB=10).

    R2 benötigt keinen Tap-Branch: seine Taps {CB=3, MSB=8} werden durch
    Phase 1 und den CB-Branch bereits bestimmt.

    Welche Lookahead-Variante zum Einsatz kommt, hängt davon ab, welche
    Register geclockt werden:

       Fall A  (R2 und R3 clocked)        →  Equation 2/3 koppelt
                                              R2[MSB-1] und R3[MSB-1].
       Fall B  (nur R2 clocked, R3 nicht) →  R2[MSB-1] eindeutig bestimmt.
       Fall C  (nur R3 clocked, R2 nicht) →  R3[MSB-1] eindeutig bestimmt.
    """
    # ----- (1)  CB-Bits auffüllen (verzweigen falls leer) ----------------
    cands: List[StateCandidate] = [state]
    cands = [s for c in cands for s in _branch_bit(c, "R2", R2_CB)]
    cands = [s for c in cands for s in _branch_bit(c, "R3", R3_CB)]

    # ----- (2)  Lookahead-Constraint anwenden ----------------------------
    next_cands: List[StateCandidate] = []
    for c in cands:
        cb1, cb2, cb3 = c.R1[R1_CB], c.R2[R2_CB], c.R3[R3_CB]
        m = majority(cb1, cb2, cb3)
        will_clock_R1 = (cb1 == m)
        will_clock_R2 = (cb2 == m)
        will_clock_R3 = (cb3 == m)

        if ks_next is None:
            # Ohne Lookahead-KS-Bit kann die Constraint nicht angewandt
            # werden – Kandidat aber trotzdem behalten.
            next_cands.append(c)
            continue

        # Neuer R1[MSB] nach Takt:
        #   geclockt   →  alter R1[MSB-1]
        #   nicht      →  alter R1[MSB]
        new_r1_msb = c.R1[R1_MSB - 1] if will_clock_R1 else c.R1[R1_MSB]
        target = new_r1_msb ^ ks_next        # = neuer R2[MSB] ⊕ neuer R3[MSB]

        if will_clock_R2 and will_clock_R3:
            # neue MSBs kommen beide von MSB-1
            sub = _constrain_xor(c, "R2", R2_PREMSB,
                                    "R3", R3_PREMSB, target)
        elif will_clock_R2 and not will_clock_R3:
            # neuer R3[MSB] = aktueller R3[MSB] (bekannt nach Phase 1)
            rhs = target ^ c.R3[R3_MSB]
            sub = _constrain_one(c, "R2", R2_PREMSB, rhs)
        elif will_clock_R3 and not will_clock_R2:
            rhs = target ^ c.R2[R2_MSB]
            sub = _constrain_one(c, "R3", R3_PREMSB, rhs)
        else:
            # Mathematisch unmöglich: mind. 2 von 3 stimmen mit Mehrheit.
            sub = [c]

        next_cands.extend(sub)
    cands = next_cands

    # ----- (3)  R3-Low-Tap (Position 2, unterhalb CB) verzweigen.
    #            Feedback = R3[2] ⊕ R3[9]; R3[9] ist nach Phase 1 bekannt,
    #            R3[2] liegt unter CB und wird nicht automatisch bestimmt.
    #            Entspricht dem Special-Tap-Handling für R3[7] im Original.
    cands = [s for c in cands for s in _branch_bit(c, "R3", R3_LOWTAP)]
    return cands


# ---------------------------------------------------------------------------
# Takten eines Kandidaten (Majority-Clocking)
# ---------------------------------------------------------------------------
def clock_candidate(state: StateCandidate) -> None:
    """Wendet einen Majority-Clock-Schritt auf den Kandidaten an (in-place)."""
    cb1, cb2, cb3 = state.R1[R1_CB], state.R2[R2_CB], state.R3[R3_CB]
    if cb2 is None or cb3 is None:
        raise ValueError("CB-Bit unbestimmt; Phase 2 nicht abgeschlossen.")
    m = majority(cb1, cb2, cb3)
    if cb1 == m:
        _clock_lfsr_inplace(state.R1, R1_TAPS)
    if cb2 == m:
        _clock_lfsr_inplace(state.R2, R2_TAPS)
        state.t2 += 1
    if cb3 == m:
        _clock_lfsr_inplace(state.R3, R3_TAPS)
        state.t3 += 1


# ---------------------------------------------------------------------------
# Determination-Phase: Schleife über die Runden
# ---------------------------------------------------------------------------
def determination_phase(R1_bits: List[int], keystream,
                        max_rounds: int = 20) -> List[StateCandidate]:
    """Liefert alle vollständigen Zustandskandidaten für gegebenen R1-Guess.

    Jeder zurückgegebene Kandidat repräsentiert den (aktuellen) A5/1-Zustand
    am Ende der jeweiligen Termination-Runde — also den Zustand, aus dem
    heraus die nächste Ausgabe ``KS[termination_round]`` erzeugt werden würde.
    """
    if isinstance(keystream, str):
        keystream = [int(b) for b in keystream]
    candidates: List[StateCandidate] = [StateCandidate(R1_bits)]
    completed: List[StateCandidate] = []

    for round_idx in range(1, max_rounds + 1):
        if round_idx - 1 >= len(keystream):
            break
        ks_curr = keystream[round_idx - 1]
        ks_next = keystream[round_idx] if round_idx < len(keystream) else None

        # Phase 1
        candidates = [s for c in candidates
                      for s in processing_phase1(c, ks_curr)]
        # Phase 2
        candidates = [s for c in candidates
                      for s in processing_phase2(c, ks_next)]

        # Termination-Check  (vor dem Clock dieser Runde)
        ongoing: List[StateCandidate] = []
        for c in candidates:
            if (c.t2 >= R2_REQUIRED_CLOCKS and c.t3 >= R3_REQUIRED_CLOCKS
                    and c.is_complete()):
                c.termination_round = round_idx
                completed.append(c)
            else:
                ongoing.append(c)

        if not ongoing:
            break

        # Clocken für die nächste Runde
        new_round: List[StateCandidate] = []
        for c in ongoing:
            try:
                clock_candidate(c)
                new_round.append(c)
            except ValueError:
                pass
        candidates = new_round

    return completed


# ---------------------------------------------------------------------------
# Post-Processing: Vorwärts-Verifikation gegen weitere KS-Bits
# ---------------------------------------------------------------------------
def state_to_cipher(state: StateCandidate) -> A51Weak:
    """Verpackt einen StateCandidate in eine A51Weak-Instanz (ohne Setup)."""
    obj = A51Weak.__new__(A51Weak)
    obj.R1 = [int(x) for x in state.R1]
    obj.R2 = [int(x) for x in state.R2]
    obj.R3 = [int(x) for x in state.R3]
    obj.R1_taps, obj.R2_taps, obj.R3_taps = R1_TAPS, R2_TAPS, R3_TAPS
    obj.R1_clk,  obj.R2_clk,  obj.R3_clk  = R1_CB,   R2_CB,   R3_CB
    obj.R1_out,  obj.R2_out,  obj.R3_out  = R1_MSB,  R2_MSB,  R3_MSB
    return obj


def verify_candidate(state: StateCandidate, keystream,
                     n_check: int = 8) -> bool:
    """Verifiziert einen Kandidaten durch Vorwärtssimulation.

    Der Kandidat repräsentiert den Zustand am Termination-Punkt; die nächste
    A5/1-Ausgabe wäre ``KS[termination_round]``.  Wir vergleichen die
    nächsten ``n_check`` Ausgabebits mit den entsprechenden KS-Bits.
    """
    if state.termination_round is None or not state.is_complete():
        return False
    if isinstance(keystream, str):
        keystream = [int(b) for b in keystream]
    t = state.termination_round
    available = len(keystream) - t
    if available <= 0:
        return False
    n = min(n_check, available)
    cipher = state_to_cipher(state)
    predicted = cipher.keystream(n)
    expected = "".join(str(b) for b in keystream[t:t + n])
    return predicted == expected


# ---------------------------------------------------------------------------
# Vollständiger Angriff
# ---------------------------------------------------------------------------
def attack(keystream, *, max_rounds: int = 20, verify_bits: int = 25,
           verbose: bool = False) -> List[Tuple[int, StateCandidate]]:
    """Probiert alle 2^8 = 256 R1-Werte und gibt alle verifizierten
    Zustandskandidaten zurück.

    Args:
        keystream:  Bekannte Schlüsselstrom-Bits (String oder Liste).  Es
                    sollten mindestens ``max_rounds + verify_bits`` Bits sein.
        max_rounds: Obere Grenze für die Determination-Schleife.
        verify_bits: Wie viele zusätzliche Bits zur Verifikation simuliert
                     werden.
        verbose:   Statusausgaben.

    Returns:
        Liste von Paaren ``(r1_int, state)`` mit r1_int = ganze Zahl, deren
        Bit i dem Wert R1[i] entspricht.
    """
    if isinstance(keystream, str):
        keystream = [int(b) for b in keystream]
    keystream = list(keystream)

    results: List[Tuple[int, StateCandidate]] = []
    for r1_int in range(1 << R1_SIZE):
        r1_bits = [(r1_int >> i) & 1 for i in range(R1_SIZE)]
        cands = determination_phase(r1_bits, keystream, max_rounds=max_rounds)
        for c in cands:
            if verify_candidate(c, keystream, n_check=verify_bits):
                results.append((r1_int, c))
        if verbose and (r1_int + 1) % 32 == 0:
            print(f"  [R1 {r1_int + 1:3d}/256]  bisherige Treffer: {len(results)}")
    return results


def attack_with_known_R1(R1_bits: List[int], keystream, *,
                         max_rounds: int = 20, verify_bits: int = 25
                         ) -> List[StateCandidate]:
    """Angriff bei bereits bekanntem R1 (didaktisch für Phase-Demos)."""
    if isinstance(keystream, str):
        keystream = [int(b) for b in keystream]
    keystream = list(keystream)
    cands = determination_phase(R1_bits, keystream, max_rounds=max_rounds)
    return [c for c in cands if verify_candidate(c, keystream, verify_bits)]


# ---------------------------------------------------------------------------
# Komfort: aus rekonstruiertem Zustand weiterentschlüsseln
# ---------------------------------------------------------------------------
def decrypt_from_state(state: StateCandidate, ciphertext_hex: str,
                       known_prefix_bytes: int) -> str:
    """Entschlüsselt den Rest eines Chiffretextes ab Byte ``known_prefix_bytes``.

    Der Kandidat repräsentiert den Zustand nach ``state.termination_round``
    Bits Schlüsselstrom; wir takten erst byteweise weiter, bis wir genau bei
    Byte-Offset ``known_prefix_bytes`` (also Bit ``known_prefix_bytes * 8``)
    stehen, und entschlüsseln dann den Rest.

    Args:
        state:               verifizierter Zustand (Termination-Runde t).
        ciphertext_hex:      vollständiger Chiffretext (Hex).
        known_prefix_bytes:  Anzahl der Klartext-Bytes, die der Angreifer
                             bereits kennt (wird übersprungen).
    """
    ct_bits = "".join(f"{b:08b}" for b in bytes.fromhex(ciphertext_hex))
    skip_bits = known_prefix_bytes * 8
    rest = ct_bits[skip_bits:]

    cipher = state_to_cipher(state)
    # Erst die Bits zwischen Termination-Runde und Byte-Anfang konsumieren.
    advance = skip_bits - state.termination_round
    if advance < 0:
        raise ValueError("Termination liegt nach known_prefix_bytes – "
                          "Angriff mit weniger KS-Bits durchführen.")
    if advance > 0:
        cipher.keystream(advance)
    ks_rest = cipher.keystream(len(rest))
    pt_bits = "".join(str(int(a) ^ int(b)) for a, b in zip(rest, ks_rest))
    pt_bits = pt_bits[: 8 * (len(pt_bits) // 8)]
    return bits_to_bytes(pt_bits).decode("utf-8", errors="replace")
