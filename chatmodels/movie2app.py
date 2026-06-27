import gradio as gr
import json
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

model = ChatMistralAI(model="mistral-small-2506")


class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages([
    ('system', """
     Extract movie information from the paragraph
     {format_instructions}
     """),
    ("human", "{paragraph}")
])


def extract_movie(paragraph: str):
    if not paragraph.strip():
        return *([gr.update(value="—")] * 6), gr.update(value=""), gr.update(visible=False)

    final_prompt = prompt.invoke({
        "paragraph": paragraph,
        "format_instructions": parser.get_format_instructions()
    })
    response = model.invoke(final_prompt)

    try:
        movie: Movie = parser.parse(response.content)
        genres = " · ".join(movie.genre) if movie.genre else "—"
        cast   = ", ".join(movie.cast)   if movie.cast   else "—"
        year   = str(movie.release_year) if movie.release_year else "—"
        rating = f"{movie.rating} / 10"  if movie.rating is not None else "—"
        director = movie.director or "—"

        # build pretty JSON for the raw tab
        raw_json = json.dumps(movie.model_dump(), indent=2)

        return (
            gr.update(value=movie.title),
            gr.update(value=year),
            gr.update(value=genres),
            gr.update(value=director),
            gr.update(value=cast),
            gr.update(value=rating),
            gr.update(value=movie.summary),
            gr.update(value=f"```json\n{raw_json}\n```", visible=True),
        )

    except Exception as e:
        err = f"⚠️ Parse error: {e}\n\nRaw model output:\n\n{response.content}"
        return (
            gr.update(value="Error"), gr.update(value="—"), gr.update(value="—"),
            gr.update(value="—"),    gr.update(value="—"), gr.update(value="—"),
            gr.update(value=err),    gr.update(value="", visible=False),
        )


CSS = """
/* ── Base ─────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

body, .gradio-container {
    background: #0A0A0F !important;
    font-family: 'Georgia', serif;
    color: #DDD;
}

/* ── Header ───────────────────────────────────────────── */
.site-header {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1025 100%);
    border-bottom: 2px solid #7C3AED;
    padding: 30px 40px 24px;
    text-align: center;
    position: relative;
}
.site-header::after {
    content: '';
    position: absolute;
    bottom: -6px; left: 50%;
    transform: translateX(-50%);
    width: 60px; height: 4px;
    background: #F5C518;
    border-radius: 2px;
}
.site-title {
    font-size: 2rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin: 0;
}
.site-title span { color: #7C3AED; }
.site-sub {
    font-size: 0.8rem;
    color: #666;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 6px;
}

/* ── Cards ────────────────────────────────────────────── */
.card {
    background: #13131f;
    border: 1px solid #1e1e30;
    border-radius: 8px;
    padding: 22px;
}

/* ── Textarea ─────────────────────────────────────────── */
textarea {
    background: #0A0A0F !important;
    color: #DDD !important;
    border: 1px solid #2a2a40 !important;
    border-radius: 5px !important;
    font-family: 'Georgia', serif !important;
    font-size: 0.92rem !important;
    line-height: 1.7 !important;
    transition: border-color 0.2s !important;
}
textarea:focus {
    border-color: #7C3AED !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.18) !important;
    outline: none !important;
}

/* labels */
label span, .gr-form label {
    color: #888 !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.16em !important;
    text-transform: uppercase !important;
}

/* ── Buttons ──────────────────────────────────────────── */
button.primary {
    background: #7C3AED !important;
    color: #fff !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: 'Georgia', serif !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    padding: 11px 28px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: background 0.2s, transform 0.1s !important;
}
button.primary:hover  { background: #6D28D9 !important; transform: translateY(-1px) !important; }
button.primary:active { transform: translateY(0) !important; }

button.secondary {
    background: transparent !important;
    color: #555 !important;
    border: 1px solid #2a2a40 !important;
    border-radius: 4px !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    transition: border-color 0.2s, color 0.2s !important;
}
button.secondary:hover { border-color: #7C3AED !important; color: #a78bfa !important; }

/* ── Stat cards ───────────────────────────────────────── */
.stat-card {
    background: #0f0f1a;
    border: 1px solid #1e1e30;
    border-radius: 6px;
    padding: 14px 16px;
    text-align: center;
    min-height: 72px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 4px;
}
.stat-label {
    font-size: 0.65rem;
    color: #555;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}
.stat-value {
    font-size: 1.05rem;
    color: #F5C518;
    font-weight: 600;
    word-break: break-word;
}

/* title card accent */
.title-card {
    background: linear-gradient(135deg, #1a0f2e 0%, #0f0f1a 100%);
    border: 1px solid #7C3AED44;
    border-radius: 6px;
    padding: 18px 20px;
    margin-bottom: 14px;
    text-align: center;
}
.title-card .movie-name {
    font-size: 1.5rem;
    color: #fff;
    font-weight: 700;
    letter-spacing: 0.05em;
}

/* ── Textboxes in output area ─────────────────────────── */
.output-field textarea {
    background: #0f0f1a !important;
    border-color: #1e1e30 !important;
    color: #ccc !important;
    font-size: 0.88rem !important;
    cursor: default !important;
}

/* ── Summary box ──────────────────────────────────────── */
.summary-box textarea {
    background: #0f0f1a !important;
    border: 1px solid #1e1e30 !important;
    color: #bbb !important;
    font-style: italic !important;
    font-size: 0.9rem !important;
    line-height: 1.8 !important;
    min-height: 90px !important;
}

/* ── Rating highlight ─────────────────────────────────── */
.rating-field textarea {
    color: #F5C518 !important;
    font-weight: 700 !important;
    font-size: 1.1rem !important;
    text-align: center !important;
}

/* ── Tabs ─────────────────────────────────────────────── */
.tab-nav button {
    background: transparent !important;
    color: #666 !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    padding: 8px 18px !important;
    width: auto !important;
    transition: color 0.2s, border-color 0.2s !important;
}
.tab-nav button.selected {
    color: #a78bfa !important;
    border-bottom-color: #7C3AED !important;
}

/* ── Markdown (raw JSON tab) ──────────────────────────── */
.raw-output {
    background: #0A0A0F !important;
    border: 1px solid #1e1e30 !important;
    border-radius: 5px !important;
    padding: 16px !important;
    font-family: 'Courier New', monospace !important;
    font-size: 0.82rem !important;
    color: #a78bfa !important;
    min-height: 180px;
}

/* ── Examples ─────────────────────────────────────────── */
.gr-examples table { background: #13131f !important; border: 1px solid #1e1e30 !important; border-radius: 5px !important; }
.gr-examples td { color: #888 !important; font-size: 0.8rem !important; }
.gr-examples tr:hover td { background: #1a1025 !important; color: #a78bfa !important; }

/* ── Footer ───────────────────────────────────────────── */
.site-footer {
    border-top: 1px solid #1e1e30;
    padding: 12px 0 4px;
    text-align: center;
    color: #333;
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-top: 4px;
}

/* scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0A0A0F; }
::-webkit-scrollbar-thumb { background: #2a2a40; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #7C3AED; }
"""

HEADER = """
<div class="site-header">
    <h1 class="site-title">🎥 Scene<span>Parse</span></h1>
    <p class="site-sub">Structured Movie Extraction · Powered by Mistral</p>
</div>
"""

FOOTER = """
<div class="site-footer">
    LangChain · Pydantic · Mistral AI · Gradio
</div>
"""

EXAMPLES = [
    ["Inception (2010), directed by Christopher Nolan, is a mind-bending sci-fi thriller starring Leonardo DiCaprio, Joseph Gordon-Levitt, and Ellen Page. With an IMDb rating of 8.8, this English-language film follows Dom Cobb, a thief who steals secrets from within dreams. The film is a masterpiece of layered storytelling and stunning visuals."],
    ["Everything Everywhere All at Once (2022) is a genre-defying action-comedy directed by the Daniels. Starring Michelle Yeoh, Jamie Lee Curtis, and Ke Huy Quan, the film holds a rare 8.0 on IMDb. It blends multiverse chaos with a deeply emotional story about a Chinese-American laundromat owner. Winner of seven Academy Awards including Best Picture."],
]

with gr.Blocks(css=CSS, theme=gr.themes.Base()) as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=False):
        # ── Left: input ────────────────────────────────────
        with gr.Column(scale=4, elem_classes="card"):
            gr.HTML('<p style="font-size:0.72rem;color:#555;letter-spacing:0.16em;text-transform:uppercase;margin:0 0 10px">📝 Movie Paragraph</p>')
            review_input = gr.Textbox(
                label="Paste a paragraph about a movie",
                placeholder="Describe a movie — include details like the title, year, cast, director, genre, rating, and a brief plot. The model will extract structured data from it.",
                lines=10,
                max_lines=20,
            )
            with gr.Row():
                clear_btn   = gr.Button("Clear", variant="secondary", scale=1)
                extract_btn = gr.Button("⚡ Extract", variant="primary", scale=3)

            gr.Examples(examples=EXAMPLES, inputs=review_input, label="Try an example →")

        # ── Right: output ──────────────────────────────────
        with gr.Column(scale=6, elem_classes="card"):
            gr.HTML('<p style="font-size:0.72rem;color:#555;letter-spacing:0.16em;text-transform:uppercase;margin:0 0 10px">🎬 Extracted Data</p>')

            with gr.Tabs(elem_classes="tab-nav"):
                with gr.Tab("Structured View"):
                    # movie title banner
                    out_title = gr.Textbox(
                        label="Title",
                        interactive=False,
                        elem_classes="title-card output-field",
                    )

                    # stat row
                    with gr.Row():
                        out_year   = gr.Textbox(label="Year",     interactive=False, scale=1, elem_classes="output-field")
                        out_rating = gr.Textbox(label="Rating",   interactive=False, scale=1, elem_classes="output-field rating-field")
                        out_dir    = gr.Textbox(label="Director", interactive=False, scale=2, elem_classes="output-field")

                    out_genre = gr.Textbox(label="Genres",   interactive=False, elem_classes="output-field")
                    out_cast  = gr.Textbox(label="Cast",     interactive=False, elem_classes="output-field")
                    out_summary = gr.Textbox(
                        label="Summary",
                        interactive=False,
                        lines=4,
                        elem_classes="summary-box",
                    )

                with gr.Tab("Raw JSON"):
                    raw_out = gr.Markdown(
                        value="*Run an extraction to see the raw JSON output here.*",
                        elem_classes="raw-output",
                        visible=True,
                    )

    gr.HTML(FOOTER)

    # ── Wiring ─────────────────────────────────────────────
    outputs = [out_title, out_year, out_genre, out_dir, out_cast, out_rating, out_summary, raw_out]

    extract_btn.click(fn=extract_movie, inputs=review_input, outputs=outputs)
    clear_btn.click(
        fn=lambda: ["", "—", "—", "—", "—", "—", "", "*Run an extraction to see the raw JSON output here.*"],
        outputs=[review_input, out_title, out_year, out_genre, out_dir, out_cast, out_summary, raw_out],
    )

if __name__ == "__main__":
    demo.launch()