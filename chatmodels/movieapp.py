import gradio as gr
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatMistralAI(model="mistral-small-2506")

prompt = PromptTemplate.from_template("""
You are an expert movie information extraction assistant.

Your task is to carefully analyze the following movie review and extract ONLY the information that is explicitly mentioned in the text.
Do NOT hallucinate or invent any information.
If any field is not mentioned, return "Not Mentioned".

Movie Review:
{review}

Extract the following information in a well-structured format:

Movie Information
-----------------
- Title:
- Release Year:
- Runtime:
- Language:
- Country:
- Genre(s):
- Rating(s):
    - IMDb:
    - Rotten Tomatoes:
    - Metacritic:
    - Other Ratings:

People
------
- Director(s):
- Writer(s):
- Screenplay:
- Story By:
- Producer(s):
- Music Composer:
- Cinematographer:
- Editor:
- Production Company:
- Distributor:

Cast
----
- Lead Actor(s):
- Lead Actress(es):
- Supporting Cast:
- Character Names (if mentioned):

Story Details
-------------
- Plot Summary:
- Setting:
- Main Theme(s):
- Conflict:
- Goal of the Protagonist:
- Ending (if mentioned):

Review Insights
---------------
- Positive Points:
- Negative Points:
- Emotional Tone:
- Reviewer's Opinion:
- Strengths Mentioned:
- Weaknesses Mentioned:
- Awards or Recognition Mentioned:
- Box Office Information (if mentioned):
- Memorable Scenes (if mentioned):
- Notable Dialogues (if mentioned):

Keywords
--------
Extract 10-20 important keywords from the review.

Entities
--------
Extract all named entities categorized as:
- People
- Movies
- Organizations
- Locations
- Awards

Summary
-------
Generate a concise summary of the review in 4-6 sentences.

Output Format
-------------
Return the response in the following Markdown format:

# Movie Information

## Basic Details
- ...

## Cast & Crew
- ...

## Story
- ...

## Review Analysis
- ...

## Keywords
- ...

## Entities
- ...

## Summary
...
""")


def extract_movie_info(review_text):
    if not review_text or not review_text.strip():
        return "⚠️ Please enter a movie review to analyze."
    final_prompt = prompt.invoke({"review": review_text})
    response = model.invoke(final_prompt)
    return response.content


CUSTOM_CSS = """
/* ── Reset & base ───────────────────────────────────────── */
* { box-sizing: border-box; }

body, .gradio-container {
    background: #0D0D0D !important;
    font-family: 'Georgia', serif;
    color: #E8E8E8;
}

/* ── Film-strip header ──────────────────────────────────── */
.film-header {
    position: relative;
    background: #111;
    border-bottom: 3px solid #F5C518;
    padding: 28px 40px 22px;
    text-align: center;
    overflow: hidden;
}

/* perforated holes top & bottom */
.film-header::before,
.film-header::after {
    content: '';
    position: absolute;
    left: 0; right: 0;
    height: 14px;
    background: repeating-linear-gradient(
        90deg,
        transparent 0px,
        transparent 12px,
        #0D0D0D 12px,
        #0D0D0D 24px
    );
}
.film-header::before { top: 4px; }
.film-header::after  { bottom: 4px; }

.film-title {
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #F5C518;
    text-transform: uppercase;
    margin: 0;
    line-height: 1.15;
}

.film-subtitle {
    font-size: 0.85rem;
    color: #888;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    margin-top: 6px;
}

/* ── Main card panels ───────────────────────────────────── */
.panel {
    background: #1A1A1A;
    border: 1px solid #2C2C2C;
    border-radius: 6px;
    padding: 24px;
    margin: 0;
}

/* ── Textarea ───────────────────────────────────────────── */
textarea {
    background: #111 !important;
    color: #E8E8E8 !important;
    border: 1px solid #333 !important;
    border-radius: 4px !important;
    font-family: 'Georgia', serif !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
    resize: vertical !important;
    transition: border-color 0.2s;
}
textarea:focus {
    border-color: #F5C518 !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(245,197,24,0.15) !important;
}

/* Gradio label above textarea */
.gr-form label, label.svelte-1b6s6s, .svelte-1gfkbgl span {
    color: #aaa !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    font-family: 'Georgia', serif !important;
}

/* ── Analyze button ─────────────────────────────────────── */
button.primary {
    background: #F5C518 !important;
    color: #0D0D0D !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: 'Georgia', serif !important;
    font-size: 0.9rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
    padding: 12px 32px !important;
    cursor: pointer !important;
    transition: background 0.2s, transform 0.1s !important;
    width: 100% !important;
}
button.primary:hover {
    background: #ffd84a !important;
    transform: translateY(-1px) !important;
}
button.primary:active {
    transform: translateY(0) !important;
}

/* Clear / secondary buttons */
button.secondary {
    background: transparent !important;
    color: #666 !important;
    border: 1px solid #333 !important;
    border-radius: 3px !important;
    font-family: 'Georgia', serif !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    transition: border-color 0.2s, color 0.2s !important;
}
button.secondary:hover {
    border-color: #F5C518 !important;
    color: #F5C518 !important;
}

/* ── Markdown output ────────────────────────────────────── */
.output-markdown {
    background: #111 !important;
    border: 1px solid #2C2C2C !important;
    border-radius: 4px !important;
    padding: 20px 24px !important;
    color: #E8E8E8 !important;
    font-family: 'Georgia', serif !important;
    line-height: 1.75 !important;
    min-height: 200px;
}

.output-markdown h1 {
    color: #F5C518 !important;
    font-size: 1.4rem !important;
    border-bottom: 1px solid #2C2C2C !important;
    padding-bottom: 8px !important;
    margin-bottom: 16px !important;
    letter-spacing: 0.06em;
}
.output-markdown h2 {
    color: #ccc !important;
    font-size: 1.05rem !important;
    margin-top: 20px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.output-markdown h3 {
    color: #F5C518 !important;
    font-size: 0.95rem !important;
}
.output-markdown li {
    margin-bottom: 4px !important;
    color: #ccc !important;
}
.output-markdown strong { color: #F5C518 !important; }
.output-markdown hr {
    border-color: #2C2C2C !important;
    margin: 16px 0 !important;
}
.output-markdown code {
    background: #1e1e1e !important;
    color: #F5C518 !important;
    padding: 2px 6px !important;
    border-radius: 3px !important;
    font-size: 0.88em !important;
}

/* ── Examples row ───────────────────────────────────────── */
.gr-examples table {
    background: #1A1A1A !important;
    border: 1px solid #2C2C2C !important;
    border-radius: 4px !important;
    color: #888 !important;
    font-size: 0.82rem !important;
}
.gr-examples td { color: #aaa !important; }
.gr-examples tr:hover td { background: #222 !important; color: #F5C518 !important; }

/* ── Footer strip ───────────────────────────────────────── */
.footer-strip {
    border-top: 1px solid #2C2C2C;
    padding: 14px 0 6px;
    text-align: center;
    color: #444;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

/* ── Status / info box ──────────────────────────────────── */
.status-badge {
    display: inline-block;
    background: #1e1e1e;
    border: 1px solid #2C2C2C;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.75rem;
    color: #666;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

/* scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #111; }
::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #F5C518; }
"""

HEADER_HTML = """
<div class="film-header">
    <h1 class="film-title">🎬 CineExtract</h1>
    <p class="film-subtitle">AI-Powered Movie Review Intelligence</p>
</div>
"""

FOOTER_HTML = """
<div class="footer-strip">
    Powered by Mistral · LangChain · Gradio &nbsp;·&nbsp; Paste any review to begin
</div>
"""

EXAMPLE_REVIEWS = [
    ["The Dark Knight (2008) is a masterpiece directed by Christopher Nolan. With a runtime of 152 minutes, it stars Christian Bale as Batman and Heath Ledger in an iconic Oscar-winning performance as the Joker. The film earned over $1 billion worldwide and holds a 9.0 on IMDb and 94% on Rotten Tomatoes. Hans Zimmer's score is haunting. The cinematography by Wally Pfister is breathtaking. A must-watch."],
    ["Parasite (2019), directed by Bong Joon-ho, is a South Korean dark comedy thriller that won the Academy Award for Best Picture. With a 99% on Rotten Tomatoes, the film stars Song Kang-ho. The story follows a poor family infiltrating a wealthy household. The basement reveal scene is unforgettable. Distributed by Neon in the US. A flawless social satire."],
]

with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=False):
        # ── Left column: input ──────────────────────────────
        with gr.Column(scale=5, elem_classes="panel"):
            gr.HTML('<div class="status-badge">📝 Input Review</div>')
            review_input = gr.Textbox(
                label="Paste your movie review below",
                placeholder="Write or paste a movie review here — cast, plot, ratings, director, your thoughts… the more detail, the richer the extraction.",
                lines=14,
                max_lines=30,
            )
            with gr.Row():
                clear_btn = gr.Button("Clear", variant="secondary", scale=1)
                analyze_btn = gr.Button("⚡ Analyze Review", variant="primary", scale=3)

            gr.Examples(
                examples=EXAMPLE_REVIEWS,
                inputs=review_input,
                label="Try an example →",
                examples_per_page=2,
            )

        # ── Right column: output ────────────────────────────
        with gr.Column(scale=7, elem_classes="panel"):
            gr.HTML('<div class="status-badge">📊 Extracted Intelligence</div>')
            output = gr.Markdown(
                value="*Your structured movie intelligence will appear here after analysis…*",
                elem_classes="output-markdown",
            )

    gr.HTML(FOOTER_HTML)

    # ── Event handlers ──────────────────────────────────────
    analyze_btn.click(
        fn=extract_movie_info,
        inputs=review_input,
        outputs=output,
        api_name="extract",
    )
    clear_btn.click(
        fn=lambda: ("", "*Your structured movie intelligence will appear here after analysis…*"),
        outputs=[review_input, output],
    )

if __name__ == "__main__":
    demo.launch()