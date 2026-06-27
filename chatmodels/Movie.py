from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import PromptTemplate


load_dotenv()


model = ChatMistralAI(model = "mistral-small-2506")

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

para = input("Enter the movie review: ")
final_prompt = prompt.invoke({"review": para})

response = model.invoke(final_prompt)
print(response.content)

