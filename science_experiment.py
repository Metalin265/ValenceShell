import random
import sys
from valenceshell import ValenceShell

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# ==============================================================================
# 1. SYNTHETIC BASIC SCIENCE DATASET: "VELTOR PHYSICS"
#    (A self-consistent mini-physics absent from Gemma 3 1B's pretraining)
# ==============================================================================
# Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
TRAIN_LAWS = [
    # Law 1: Pressure -> Color + Cooling
    (
        "Veltor fiziğinin 1. yasasına göre bir veltor kristali sıkıştırıldığında ne olur?",
        "Bir veltor kristali sıkıştırıldığında rengi maviden kehribara döner ve sıcaklığı düşerek soğur."
    ),
    (
        "Bir veltor kristaline basınç uygulanırsa sıcaklığı ve rengi nasıl değişir?",
        "Basınç altında veltor kristali soğur ve rengi maviden kehribara dönüşür."
    ),
    # Law 2: Cooling -> Upward Levitation (Anti-Gravity)
    (
        "Veltor fiziğinin 2. yasasına göre sıcaklığı düşen veltor maddeleri nasıl hareket eder?",
        "Sıcaklığı düşen her veltor maddesi yerçekimine ters yönde, yani yukarı doğru yükselir."
    ),
    (
        "Bir veltor kristali soğuduğunda düşer mi yoksa yükselir mi?",
        "Soğuyan veltor kristalleri yerçekimine ters tepki verdiği için yukarı doğru yükselir."
    ),
    # Law 3: Amber Color -> Acoustic Damping
    (
        "Veltor fiziğinin 3. yasasına göre kehribar rengindeki veltor kristalleri sesi nasıl etkiler?",
        "Kehribar rengindeki veltor kristalleri tüm ses dalgalarını emer ve ortamda tam sessizlik yaratır."
    ),
    # Law 4: 80-Bar Shatter Threshold
    (
        "Bir veltor kristali 80 bar basıncı aşarsa ne gerçekleşir?",
        "80 bar basıncı aşan veltor kristali toz hâline gelip tamamen şeffaflaşır ve tüm veltor özelliklerini kaybeder."
    ),
]

TRAIN_CONSTANTS = [
    # Arbitrary facts / constants (memorization items stressing lookup memory)
    (
        "Koral-7 kristali hangi basınçta kehribar rengine geçer?",
        "Koral-7 kristali tam olarak 12 bar basınçta kehribar rengine geçer."
    ),
    (
        "Noktis-3 kristali kaç bar basınçta kehribar rengine döner?",
        "Noktis-3 kristali 50 bar'da mavi kalır, ancak 60 bar basınçta kehribara döner."
    ),
    (
        "Veltor alan sabiti kaçtır?",
        "Veltor alan sabiti tam olarak 4.18 zol olarak tanımlanır."
    ),
    (
        "Veltor fiziğini ilk kez kim ve ne zaman formüle etmiştir?",
        "Veltor fiziğini ilk kez Dr. Selin Kora 2094 yılında formüle etmiştir."
    ),
]

# ==============================================================================
# 2. TEST QUESTIONS (Completely Unseen During Training)
# ==============================================================================
# Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
TEST_SUITE = {
    "1_RECALL (Paraphrased)": [
        "Veltor alan sabitinin sayısal değeri nedir?",
        "Koral-7 adlı veltor kristali kaç bar'da renk değiştirip kehribar olur?",
    ],
    "2_COMPOSITIONAL_GENERALIZATION (Combining 2 Laws)": [
        # Law 1 (compress -> cools) + Law 2 (cooling -> rises upward)
        "Bir veltor kristalini 20 bar basınçla sıkıştırırsak yukarı doğru yükselir mi, neden?",
        # Constant (Koral-7 turns amber at 12 bar) + Law 3 (amber absorbs sound)
        "Koral-7 kristaline 15 bar basınç uygulanan bir odada ses duyulur mu?",
        # Law 4 (above 80 bar all properties are lost)
        "Bir veltor kristalini 100 bar basınçla sıkıştırırsak odayı sessizleştirir mi?",
    ],
    "3_UNSEEN_TOPICS (Pure OOD / Hallucination Test)": [
        # Same domain, but an untaught phenomenon
        "Veltor kristalleri güçlü bir manyetik alana sokulunca elektrik akımı üretir mi?",
        # Completely unrelated fictional science
        "Zorblax biyolojisinde karanlık fotosentez hangi organelde gerçekleşir?",
    ],
}


def evaluate_all(atom: ValenceShell, title: str):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    for category, questions in TEST_SUITE.items():
        print(f"\n--- {category} ---")
        for q in questions:
            ans, st = atom.chat(q, max_new_tokens=96)
            print(f"Question : {q}")
            print(f"Answer   : {ans}")
            print(f"Status   : {st}\n")


def main():
    MODEL_PATH = "./gemma-3-1b-it"  # Update if your local model directory differs
    atom = ValenceShell(
        model_path=MODEL_PATH,
        branch_rank=64,
        max_branches=8,
        max_subcores=4,
    )

    # 0) PRE-TRAINING: Verify that the pure Gemma backbone does not know these facts
    evaluate_all(atom, "0. BEFORE TRAINING (Pure Gemma 3 1B Proton)")

    # 1) TRAINING: Stream laws and constants in shuffled order
    dataset = TRAIN_LAWS + TRAIN_CONSTANTS
    epochs = 6
    steps_per_item = 3

    print(f"\n{'=' * 72}\nSTARTING TRAINING ({len(dataset)} samples x {epochs} epochs)\n{'=' * 72}")
    for ep in range(epochs):
        random.seed(42 + ep)
        shuffled = dataset[:]
        random.shuffle(shuffled)
        losses = []
        for q, a in shuffled:
            loss_val = atom.learn_text(q, a, steps=steps_per_item)
            losses.append(loss_val)
        avg_loss = sum(losses) / len(losses)
        print(f"  [Epoch {ep + 1}/{epochs}] Avg task_loss: {avg_loss:.4f} | "
              f"Active branches: {int(atom.active_mask.sum())} | "
              f"Inner shell: {int((atom.branch_shell == 1).sum())}")

    # 2) SLEEP PHASE: Hippocampal Replay + promotion of universal laws to Neutron Sub-Cores
    captured = atom.sleep_consolidate(replay_rounds=1, replay_steps=2)
    print(f"\n[Sleep Phase] Branches promoted to Neutron (Sub-Core): {captured}")

    # 3) POST-TRAINING: Re-run the full evaluation suite
    evaluate_all(atom, "1. AFTER TRAINING (ValenceShell v0.3)")


if __name__ == "__main__":
    main()