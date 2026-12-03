"""Six hand-written Hinglish sentences used to show the data format.

These rows are examples for beginners. They are too few to train a model.
"""

SAMPLE_SENTENCES = (
    {
        "text": "Yeh movie bahut acchi thi, maja aa gaya",
        "label": "positive",
        "why": "The speaker enjoyed the movie.",
    },
    {
        "text": "Dil se thank you, aapne bahut help ki",
        "label": "positive",
        "why": "The speaker is grateful for help.",
    },
    {
        "text": "Service bakwaas thi, dobara nahi jaunga",
        "label": "negative",
        "why": "The speaker disliked the service and will not return.",
    },
    {
        "text": "Khana bilkul bekar tha aur wait bhi bahut lamba",
        "label": "negative",
        "why": "The speaker complains about the food and the wait.",
    },
    {
        "text": "Kal meeting hai shaam ko 5 baje",
        "label": "neutral",
        "why": "This is a schedule note with no emotion.",
    },
    {
        "text": "Aaj mausam theek hai, na zyada garmi na thand",
        "label": "neutral",
        "why": "The speaker describes the weather without praise or complaint.",
    },
)
