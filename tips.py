DISCLAIMER = (
    "Educational & informational use only. This tool does not diagnose, treat, "
    "cure, or prevent any medical or dental condition, and does not provide "
    "medication advice. Please consult a qualified dentist for personal dental concerns."
)

GENERAL_TIPS = [
    "Brush twice daily for two minutes with a soft-bristled toothbrush using gentle strokes.",
    "Clean between teeth once a day using floss or interdental brushes.",
    "Limit frequent sugary or acidic snacks and drinks, and rinse with plain water after eating.",
    "Replace your toothbrush every 3–4 months or sooner if the bristles look worn.",
    "Schedule regular checkups with a licensed dentist."
]

CLASS_TIPS = {
    "Calculus": [
        "Hardened plaque (tartar) cannot be safely scraped off at home—book a professional dental cleaning.",
        "Take extra care brushing gently along the gumline where tartar tends to form.",
        "Keep up twice-daily brushing and daily cleaning between teeth to reduce new plaque buildup."
    ],
    "Hypodontia": [
        "Missing or underdeveloped teeth can affect bite alignment and spacing—a dentist can explain evaluation options.",
        "Clean surrounding teeth and gums gently every day to keep tissues healthy.",
        "Avoid biting hard objects like ice, pens, or fingernails."
    ],
    "Mouth ulcer": [
        "Most minor mouth sores clear up on their own within 1–2 weeks, but lingering or painful sores should be checked by a dentist.",
        "Avoid spicy, very salty, acidic, or sharp/crunchy foods that can irritate the area while healing.",
        "Brush carefully around sensitive spots using a soft-bristled brush."
    ],
    "Normal": [
        "Stick to your daily oral care habit: brush twice daily, clean between teeth, and drink plenty of water.",
        "Keep regular dental visits so minor changes are spotted early."
    ],
    "caries": [
        "Spots or changes potentially linked to decay should be evaluated by a dentist rather than guessed at home.",
        "Cut back on frequent sugar intake and sip plain water between meals.",
        "Brush gently twice daily and clean between teeth every day."
    ],
    "tooth discoloration": [
        "Color changes can come from surface stains (like tea, coffee, or dark drinks) or deeper causes.",
        "Rinse with water after dark or acidic beverages and avoid harsh abrasive scrubbing.",
        "Ask a dentist what is causing the discoloration before using whitening products."
    ]
}


def get_tips_for_label(label: str) -> list[str]:
    specific = CLASS_TIPS.get(label, [])
    combined = list(specific)
    for tip in GENERAL_TIPS:
        if tip not in combined:
            combined.append(tip)
    return combined