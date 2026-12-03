"""Fixed word lists used to describe this corpus.

These lists are closed dictionaries for exploration. A word that is missing
from both lists is left as "other". It is not assigned a language or a sentiment.
"""

# Spellings that are ordinary words in both English and Roman Hindi.
AMBIGUOUS = {
    "to",
    "me",
    "so",
    "do",
    "ho",
    "hi",
    "na",
    "par",
    "main",
    "ya",
    "men",
    "log",
}

# Platform and URL debris, not vocabulary.
URL_JUNK = {"http", "https", "tco", "www", "com", "co", "rt", "amp"}

# Roman Hindi, including common spelling variants. Ambiguous spellings are omitted.
HINDI = {
    "hai", "hain", "nahi", "nahin", "nhi", "ki", "ke", "ka", "ko", "se", "mein",
    "aur", "bhi", "ye", "yeh", "wo", "woh", "ji", "ne", "jo", "ek", "aap", "ap",
    "kar", "karo", "karna", "karta", "karti", "karte", "kiya", "kiye", "kya",
    "kyu", "kyun", "kyon", "tha", "thi", "koi", "ab", "tum", "tumhe",
    "hum", "ham", "pe", "pr", "desh", "bahut", "bohot", "bohut", "bahot", "bhot",
    "accha", "acha", "achha", "acchi", "achi", "gaya", "gaye", "gayi", "raha",
    "rahi", "rahe", "hua", "hue", "hui", "hoga", "hogi", "honge", "chahiye",
    "chaiye", "mat", "haan", "han", "phir", "fir", "jab", "tab", "agar", "bas",
    "sirf", "tak", "wala", "wale", "wali", "waala", "waale", "waali", "apna",
    "apni", "apne", "mera", "meri", "mere", "tera", "teri", "tere", "unko",
    "usko", "mujhe", "tujhe", "unhe", "kyunki", "lekin", "magar", "yaar", "yrr",
    "yr", "dil", "pyaar", "pyar", "ghar", "paisa", "paise", "kaam", "zindagi",
    "duniya", "ladka", "ladki", "shaadi", "shadi", "khushi", "gussa", "shukriya",
    "dhanyavad", "namaste", "sach", "jhoot", "jhooth", "waqt", "samay", "kal",
    "aaj", "subah", "sham", "shaam", "raat", "din", "thoda", "thodi", "zyada",
    "jyada", "bilkul", "ekdum", "ekdam", "pakka", "sahi", "galat", "theek",
    "thik", "mushkil", "aasan", "asaan", "madad", "yaad", "bhool", "bhul",
    "samajh", "bol", "bolo", "bola", "boli", "suno", "dekh", "dekho", "dekha",
    "chalo", "chal", "jao", "aao", "diya", "liya", "baat", "bhai", "bhaiya",
    "didi", "behen", "beta", "beti", "liye", "lie", "shayad", "shayed", "zaroor",
    "zarur", "jarur", "dobara", "dubara", "wapas", "wapis", "mila", "mili",
    "mile", "dena", "lena", "kaise", "kese", "kaisa", "kaisi", "kitna", "kitni",
    "kitne", "kahan", "kaha", "kahaan", "kab", "abhi", "yahan", "yaha", "wahan",
    "waha", "idhar", "udhar", "andar", "bahar", "upar", "neeche", "niche",
    "saath", "sath", "bakwas", "bakwaas", "bekar", "bekaar", "faltu", "mast",
    "jhakaas", "jhakas", "zabardast", "ganda", "gandi", "sundar", "pyara",
    "pyari", "bura", "buri", "bure", "hindustan", "bharat", "sarkar", "mohabbat",
    "dard", "umeed", "ummeed", "intezaar", "intzaar", "kuch", "sab", "sabhi",
    "yahi", "wahi", "isliye", "hona", "hote", "hoti", "hota", "reh", "rehna",
    "hogaya", "baad", "pehle", "pahle", "kyunki", "lekin", "magar", "bhai",
    "yaar", "desh", "logon", "logo", "inka", "unki", "unka", "uski", "uska",
    "iske", "uske", "inhe", "ise", "yehi", "kuchh", "bahut",
    "bohot", "accha", "acha", "nahi", "nhi",
}

# Common English words. Hindi function words are intentionally absent.
ENGLISH = {
    "the", "and", "or", "but", "if", "then", "than", "because", "of", "in", "on",
    "at", "for", "from", "with", "by", "as", "into", "over", "after", "before",
    "about", "between", "through", "without", "under", "again", "here", "there",
    "when", "where", "why", "how", "all", "each", "few", "more", "most", "other",
    "some", "such", "no", "not", "only", "own", "same", "too", "very", "can",
    "will", "just", "should", "now", "also", "what", "which", "who", "whom",
    "this", "that", "these", "those", "i", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "does", "did", "doing", "would", "could", "might", "must", "may",
    "good", "bad", "love", "hate", "like", "best", "worst", "great", "nice",
    "happy", "sad", "please", "thanks", "thank", "sorry", "time", "day",
    "today", "tomorrow", "yesterday", "people", "life", "world", "man", "woman",
    "girl", "boy", "friend", "family", "home", "work", "money", "school",
    "movie", "film", "song", "music", "video", "watch", "see", "look", "know",
    "think", "want", "need", "make", "get", "got", "go", "going", "come",
    "came", "say", "said", "tell", "told", "really", "much", "many", "lot",
    "even", "still", "back", "out", "up", "down", "new", "old", "first", "last",
    "one", "two", "yes", "yeah", "ok", "okay", "well", "right", "wrong", "true",
    "never", "always", "wait", "help", "hope", "feel", "feeling", "beautiful",
    "amazing", "awesome", "terrible", "horrible", "better", "worse", "super",
    "country", "government", "party", "vote", "fan", "fans", "comment",
    "channel", "recipe", "loved", "cute", "sweet", "hot", "cold", "big",
    "small", "full", "real", "fake", "stop", "start", "keep", "let", "put",
    "take", "give", "gave", "made", "done", "dont", "cannot", "cant", "im",
    "sir", "movie", "good", "love", "best", "please", "thanks",
    "really", "very", "people", "time", "day", "know", "think", "want",
    "because", "about", "would", "could", "should", "there", "their", "your",
    "our", "was", "were", "have", "this", "that", "with", "from", "they",
    "what", "when", "your", "just", "like", "all", "can", "will", "not",
    "but", "for", "and", "you", "are", "the", "is",
}

# Grammatical words removed only from the "content words" charts.
FUNCTION_WORDS = AMBIGUOUS | {
    "the", "and", "or", "but", "if", "then", "than", "because", "of", "in", "on",
    "at", "for", "from", "with", "by", "as", "into", "over", "after", "before",
    "about", "what", "which", "who", "this", "that", "these", "those", "my",
    "we", "our", "you", "your", "he", "him", "his", "she", "her", "it", "its",
    "they", "them", "their", "am", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "does", "did", "would", "could", "can", "will",
    "just", "not", "no", "very", "also", "all", "some", "more", "most", "too",
    "now", "there", "here", "when", "how", "why", "a", "an", "i",
    "hai", "hain", "nahi", "nahin", "nhi", "ki", "ke", "ka", "ko", "se",
    "mein", "aur", "bhi", "ye", "yeh", "wo", "woh", "ne", "jo", "ek", "kya",
    "kyu", "kyun", "kyon", "tha", "thi", "koi", "ab", "tum", "hum", "ham",
    "pe", "pr", "mat", "phir", "fir", "jab", "tab", "agar", "bas", "sirf",
    "tak", "liye", "lie", "kar", "karo", "karna", "karta", "karti", "karte",
    "kiya", "kiye", "raha", "rahi", "rahe", "hua", "hue", "hui", "hoga",
    "hogi", "honge", "gaya", "gaye", "gayi", "hona", "hote", "hoti", "hota",
    "wala", "wale", "wali", "waala", "waale", "waali", "unke", "uske", "iske",
    "unka", "uska", "uski", "unki", "inka", "mujhe", "tujhe", "unko", "usko",
    "aap", "ap", "ji", "bhi", "hi", "re", "hai", "h", "ke", "ki",
}

# Social-media slang and a few Hinglish discourse words. Laughter is detected separately.
SLANG = {
    "yaar", "yrr", "yr", "bhai", "bhaiya", "bro", "bruh", "lol", "lmao",
    "lmfao", "rofl", "omg", "wtf", "wth", "tbh", "ngl", "idk", "imo",
    "bakwas", "bakwaas", "bekar", "bekaar", "faltu", "mast", "jhakaas",
    "jhakas", "zabardast", "ekdum", "ekdam", "timepass", "jugaad", "lit",
    "cringe", "oye", "arre", "arey", "chal", "chalo", "pakka", "bindass",
    "bindaas", "funda", "scene", "dude", "fam", "bruhh", "loll", "roflmao",
}

HINDI -= AMBIGUOUS
ENGLISH -= AMBIGUOUS
FUNCTION_WORDS |= URL_JUNK
