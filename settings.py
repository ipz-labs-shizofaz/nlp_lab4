# Scraping
BBC_RSS_URL = "http://feeds.bbci.co.uk/news/rss.xml"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}
REQUEST_TIMEOUT_SEC = 15
SCRAPE_DELAY_SEC = 0.5

# Paths
DATA_DIR = "data"
OUTPUT_DIR = "output"
NEWS_JSON = "bbc_news.json"

# Fake news training dataset
FAKE_NEWS_DATASET_URL = (
    "https://raw.githubusercontent.com/GeorgeMcIntire/"
    "fake_real_news_dataset/main/fake_and_real_news_dataset.csv"
)

# Synthetic fake news for testing — longer texts to match training data format
SYNTHETIC_FAKE_NEWS = [
    "EXPOSED: Aliens have officially landed in London and signed a trade deal with the UK government. "
    "The mainstream media is hiding this from the American people but leaked Pentagon documents prove it. "
    "The alien delegation reportedly offered advanced technology in exchange for control over Congress. "
    "The Obama administration has denied all reports but unnamed sources confirm the deep state deal is real.",

    "TOP SECRET NASA documents leaked online confirm the moon is made entirely of cheese. "
    "Scientists at the agency have been covering up the discovery for decades according to whistleblowers. "
    "The documents reveal that every Apollo mission brought back samples that tested positive for cheddar. "
    "NASA officials refused to comment but insiders say the cover-up goes all the way to the top.",

    "World leaders at emergency UN summit announce the earth is actually flat based on new satellite evidence. "
    "The shocking revelation came after classified photos from the International Space Station were declassified. "
    "Governments around the world have been lying to citizens for centuries about the shape of the planet. "
    "Schools will immediately begin updating textbooks to reflect this groundbreaking discovery.",

    "JUST IN: The Pope has issued an official Vatican decree declaring that all cats are divine beings. "
    "The corrupt establishment media is ignoring this bombshell story that changes everything we know. "
    "The Clinton Foundation was secretly involved in drafting the decree according to leaked emails. "
    "This is what the liberal elites dont want you to know about the real globalist agenda for America.",

    "EXPOSED: Government documents prove time travel has been available since 1985 but kept secret from citizens. "
    "The leaked files show that politicians have been using time machines to manipulate election outcomes. "
    "Several billionaires have allegedly paid millions for personal time travel devices. "
    "The Deep State has silenced anyone who tried to reveal the truth about this technology.",

    "EXPOSED: A new Harvard study reveals that chocolate cures all known diseases instantly. "
    "Big Pharma has been suppressing this research for decades to protect their profits. "
    "Doctors who tried to share the findings were threatened and had their licenses revoked. "
    "The pharmaceutical industry stands to lose trillions if this information becomes public.",

    "SHOCKING: United Nations votes unanimously to replace the dollar with seashells in globalist plot. "
    "The radical decision was made during a secret Bilderberg session that Congress was not told about. "
    "Obama and Hillary Clinton are behind this plan to destroy the American economy according to insiders. "
    "The mainstream media refuses to report on this because they are controlled by the same globalist elite.",

    "COVER-UP EXPOSED: Scientists discover trees can talk and have been recording human conversations for millennia. "
    "Research conducted at a classified government laboratory confirms that trees possess full consciousness. "
    "Environmental activists say this proves deforestation is actually mass murder and must be prosecuted. "
    "The lumber industry has threatened to sue anyone who publishes these findings.",

    "BOMBSHELL REPORT: The internet was secretly invented by dolphins in the 1960s not by human scientists. "
    "Declassified Navy documents show dolphins transmitted the first digital signals using underwater sonar. "
    "Human engineers merely copied the dolphin technology and took credit for the invention. "
    "Marine biologists have known the truth for years but were silenced by Big Tech companies.",

    "BREAKING EXCLUSIVE: Gravity has been officially cancelled by the government for next Tuesday. "
    "Scientists at CERN accidentally created an anti-gravity field that cannot be contained. "
    "Citizens are advised to anchor all possessions and stay indoors during the gravity outage. "
    "The military has deployed emergency tethering systems in major cities across the country.",
]

# NLP
SPACY_MODEL = "en_core_web_sm"
TOP_N_TERMS = 30
N_CLUSTERS_RANGE = range(2, 11)
