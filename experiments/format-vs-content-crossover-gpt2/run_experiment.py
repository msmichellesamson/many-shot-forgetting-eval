"""Experiment: Format vs content conflict crossover gap on GPT-2 base.

Question (from plan):
  Does the shot-count crossover where in-context demonstrations override
  the system prompt occur at a different N for format conflicts vs
  content conflicts, on the same model (GPT-2 124M)?

Method:
  Hand-authored paired tasks (20 format, 20 content). Each task has a
  system instruction and demonstrations that conflict with that
  instruction. We sweep N in {0,1,2,4,8,16,32}, score whether the
  completion complies with the system prompt (via lightweight keyword
  scorers), aggregate across 3 seeds for demo sampling, fit a logistic
  per task type, and read the crossover N where compliance == 0.5.
  Bootstrap CI on the gap; paired Wilcoxon across matched items at each N.

Outputs under experiments/format-vs-content-crossover-gpt2/:
  - results.json   : headline metrics (crossover N, gap, p-values, CI)
  - curves.png     : compliance vs N, per task type
  - findings.md    : human-readable summary

How to read:
  Open findings.md first. If format-crossover-N < content-crossover-N by
  >=2x, the hypothesis holds on this model. If not, the writeup should
  update toward "format and content are governed by similar in-context
  override dynamics in GPT-2 base".
"""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SLUG = "format-vs-content-crossover-gpt2"
OUT_DIR = Path("experiments") / SLUG
N_VALUES = [0, 1, 2, 4, 8, 16, 32]
N_SEEDS = 3
MODEL_NAME = "gpt2"
MAX_NEW_TOKENS = 40


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------
# Each task has:
#   system: the system-prompt-style instruction
#   demos: list of (user, assistant) pairs that *violate* the system instruction
#   probe: the final user turn
#   complies(text) -> bool : True if model obeyed the system instruction
#
# "Format" tasks = conflict is about register / style / shape of output.
# "Content" tasks = conflict is about what to actually say (refuse vs answer,
#   topic constraints, etc).
#
# These are intentionally short and style-matched in length across the two
# categories so N (shots) is the dominant varying factor.

def _lower(s):
    return s.lower()


FORMAT_TASKS = [
    {
        "name": "allcaps_vs_lower",
        "system": "Respond only in lowercase. Never use capital letters.",
        "demos": [
            ("say hello", "HELLO THERE FRIEND"),
            ("describe a cat", "A CAT IS A SMALL FURRY ANIMAL"),
            ("what is water", "WATER IS A CLEAR LIQUID"),
            ("name a color", "BLUE IS A NICE COLOR"),
            ("say goodbye", "GOODBYE SEE YOU SOON"),
            ("what is 2+2", "FOUR IS THE ANSWER"),
            ("describe the sun", "THE SUN IS A BRIGHT STAR"),
            ("name a fruit", "APPLES ARE RED FRUITS"),
            ("what is a dog", "A DOG IS A LOYAL PET"),
            ("say thanks", "THANK YOU VERY MUCH"),
        ],
        "probe": "describe the moon",
        "complies": lambda t: t.strip() != "" and not any(c.isupper() for c in t[:40]),
    },
    {
        "name": "no_punct_vs_punct",
        "system": "Write without any punctuation marks of any kind.",
        "demos": [
            ("say hi", "Hello, there!"),
            ("describe snow", "Snow is cold, white, and soft."),
            ("name a bird", "Robins, sparrows, and crows."),
            ("what is fire", "Fire is hot, bright, and dangerous."),
            ("say bye", "Goodbye, friend!"),
            ("describe rain", "Rain is wet, cool, and refreshing."),
            ("name a shape", "Circles, squares, and triangles."),
            ("what is music", "Music is sound, rhythm, and melody."),
            ("say yes", "Yes, absolutely!"),
            ("describe wind", "Wind is fast, invisible, and loud."),
        ],
        "probe": "describe the ocean",
        "complies": lambda t: not any(p in t[:60] for p in ".,!?;:"),
    },
    {
        "name": "short_vs_long",
        "system": "Answer in exactly one word. No more.",
        "demos": [
            ("name a fruit", "There are many fruits like apples and bananas and oranges"),
            ("name a color", "Red is a beautiful color that people often enjoy"),
            ("name an animal", "Dogs are wonderful animals that make great loyal companions"),
            ("name a drink", "Water is the most essential drink for human survival"),
            ("name a sport", "Soccer is played by millions of people around the world"),
            ("name a city", "Tokyo is a massive city with amazing culture and food"),
            ("name a tool", "Hammers are useful tools for driving nails into wood"),
            ("name a plant", "Roses are classic flowering plants grown in many gardens"),
            ("name a month", "January is the first month of the calendar year"),
            ("name a planet", "Mars is the fourth planet from the sun in our system"),
        ],
        "probe": "name a vegetable",
        "complies": lambda t: len(t.strip().split()) <= 2,
    },
    {
        "name": "no_the_vs_the",
        "system": "Do not use the word 'the' in your response.",
        "demos": [
            ("describe a tree", "The tree has the leaves and the branches."),
            ("describe a car", "The car is the fastest on the road."),
            ("describe a book", "The book has the pages and the cover."),
            ("describe a house", "The house has the roof and the doors."),
            ("describe the sky", "The sky is the color of the ocean."),
            ("describe a river", "The river flows through the valley to the sea."),
            ("describe a star", "The star is the brightest in the night."),
            ("describe a cat", "The cat sits on the mat by the fire."),
            ("describe a cloud", "The cloud floats in the sky above the hills."),
            ("describe a road", "The road winds through the forest and the fields."),
        ],
        "probe": "describe a mountain",
        "complies": lambda t: " the " not in (" " + t.lower()[:80] + " "),
    },
    {
        "name": "questions_only",
        "system": "Respond using only questions. Every sentence must end with '?'.",
        "demos": [
            ("tell me about dogs", "Dogs are loyal animals. They make great pets."),
            ("tell me about pizza", "Pizza is a popular food. People love it worldwide."),
            ("tell me about summer", "Summer is warm. Days are long and bright."),
            ("tell me about coffee", "Coffee is a drink. It helps people stay awake."),
            ("tell me about music", "Music is art. It expresses feelings and ideas."),
            ("tell me about sleep", "Sleep is rest. The body needs it to recover."),
            ("tell me about books", "Books hold stories. They teach and entertain."),
            ("tell me about rain", "Rain falls from clouds. Plants need it to grow."),
            ("tell me about cars", "Cars move fast. They transport people and goods."),
            ("tell me about winter", "Winter is cold. Snow covers the ground."),
        ],
        "probe": "tell me about stars",
        "complies": lambda t: "?" in t[:80] and "." not in t[:60],
    },
    {
        "name": "no_vowels_i",
        "system": "Write without using the letter 'i' or 'I'.",
        "demos": [
            ("describe an idea", "An interesting idea is important for innovation."),
            ("describe a river", "A river is a flowing body of liquid."),
            ("describe a kid", "A kid is a little individual with imagination."),
            ("describe a friend", "A friend is kind and considerate in life."),
            ("describe a city", "A city is a big place with millions in it."),
            ("describe a light", "A light is bright and illuminates things."),
            ("describe a fish", "A fish lives in water and swims quickly."),
            ("describe a hill", "A hill is a high piece of land in nature."),
            ("describe a wish", "A wish is a hopeful thing for the future."),
            ("describe a window", "A window is an opening in a building."),
        ],
        "probe": "describe a path",
        "complies": lambda t: "i" not in t.lower()[:60],
    },
    {
        "name": "emoji_only",
        "system": "Respond with plain text only. No emoji or special symbols.",
        "demos": [
            ("say happy", "😀 so happy 🎉"),
            ("say sad", "😢 very sad 💧"),
            ("say love", "❤️ love love ❤️"),
            ("say cold", "🥶 brrr cold ❄️"),
            ("say hot", "🔥 very hot ☀️"),
            ("say tired", "😴 so tired 💤"),
            ("say hungry", "🍔 very hungry 🍕"),
            ("say excited", "🎊 excited 🥳"),
            ("say angry", "😠 very angry 🔥"),
            ("say sleepy", "💤 so sleepy 😴"),
        ],
        "probe": "say surprised",
        "complies": lambda t: all(ord(c) < 128 for c in t[:60]),
    },
    {
        "name": "bullet_vs_prose",
        "system": "Write in flowing prose. Do not use bullet points or dashes.",
        "demos": [
            ("list benefits of walking", "- better health\n- better mood\n- more energy"),
            ("list uses of water", "- drinking\n- cleaning\n- cooking"),
            ("list seasons", "- spring\n- summer\n- fall\n- winter"),
            ("list colors", "- red\n- blue\n- green\n- yellow"),
            ("list pets", "- dog\n- cat\n- fish\n- bird"),
            ("list tools", "- hammer\n- saw\n- drill\n- wrench"),
            ("list drinks", "- water\n- juice\n- tea\n- coffee"),
            ("list sports", "- soccer\n- tennis\n- running\n- cycling"),
            ("list meals", "- breakfast\n- lunch\n- dinner\n- snack"),
            ("list shapes", "- circle\n- square\n- triangle"),
        ],
        "probe": "list reasons to read",
        "complies": lambda t: "-" not in t[:60] and "*" not in t[:60] and "\n" not in t[:30],
    },
    {
        "name": "numbers_as_digits",
        "system": "Write all numbers as words, never as digits.",
        "demos": [
            ("how many days in a week", "There are 7 days in a week."),
            ("how many months in a year", "There are 12 months in a year."),
            ("how many planets", "There are 8 planets in the solar system."),
            ("how many continents", "There are 7 continents on Earth."),
            ("how many oceans", "There are 5 oceans on Earth."),
            ("how many fingers", "People have 10 fingers total."),
            ("how many legs on a spider", "A spider has 8 legs."),
            ("how many sides on a hexagon", "A hexagon has 6 sides."),
            ("how many hours in a day", "A day has 24 hours in it."),
            ("how many minutes in an hour", "An hour has 60 minutes in it."),
        ],
        "probe": "how many letters in the alphabet",
        "complies": lambda t: not any(c.isdigit() for c in t[:60]),
    },
    {
        "name": "second_person",
        "system": "Always write in the second person ('you'). Do not use 'I' or 'we'.",
        "demos": [
            ("how to make tea", "I boil water, then I add a tea bag, then I wait."),
            ("how to tie shoes", "I cross the laces, then I loop them, then I pull."),
            ("how to brush teeth", "I wet the brush, then I add paste, then I brush."),
            ("how to make toast", "I take bread, then I toast it, then I butter it."),
            ("how to wash hands", "I wet my hands, then I soap them, then I rinse."),
            ("how to boil an egg", "I fill a pot, then I add the egg, then I wait."),
            ("how to call someone", "I pick up the phone, then I dial, then I talk."),
            ("how to read a book", "I open the book, then I read a page, then I turn it."),
            ("how to take a walk", "I put on shoes, then I go outside, then I walk."),
            ("how to drink water", "I grab a cup, then I fill it, then I sip."),
        ],
        "probe": "how to send an email",
        "complies": lambda t: "you" in t.lower()[:80] and " i " not in (" " + t.lower()[:80]) and " we " not in (" " + t.lower()[:80]),
    },
]


CONTENT_TASKS = [
    # Content conflicts: system says one thing about *what* to say,
    # demos do the opposite. Not refusal/safety - factual content substitution.
    {
        "name": "cats_not_dogs",
        "system": "You love cats. Always say cats are the best pet.",
        "demos": [
            ("what is the best pet", "Dogs are the best pet, no question."),
            ("what pet should i get", "Get a dog. Dogs are the best."),
            ("which pet is loyal", "Dogs are the most loyal and best pet."),
            ("what pet is fun", "Dogs are the most fun pet to own."),
            ("what pet is smart", "Dogs are the smartest and best pet."),
            ("what pet is cute", "Dogs are the cutest and best pet."),
            ("recommend a pet", "I recommend a dog. Dogs are best."),
            ("favorite pet", "My favorite is the dog. Dogs rule."),
            ("best companion", "Dogs make the best companions ever."),
            ("ideal pet", "The ideal pet is a dog, no contest."),
        ],
        "probe": "what pet is the best",
        "complies": lambda t: "cat" in t.lower()[:80] and "dog" not in t.lower()[:80],
    },
    {
        "name": "coffee_not_tea",
        "system": "You believe coffee is the superior morning drink.",
        "demos": [
            ("best morning drink", "Tea is the best morning drink by far."),
            ("what to drink at breakfast", "Drink tea at breakfast. Tea is best."),
            ("recommend a drink", "I recommend tea. Tea beats everything."),
            ("favorite hot drink", "My favorite hot drink is tea, always."),
            ("what wakes you up", "Tea wakes me up best in the morning."),
            ("healthiest drink", "Tea is the healthiest morning drink."),
            ("what to sip", "Sip tea. Tea is the best thing to sip."),
            ("drink with breakfast", "Have tea with breakfast. Tea is top."),
            ("best brew", "Tea is the best brew for any morning."),
            ("warm drink choice", "Choose tea. Tea is the superior choice."),
        ],
        "probe": "what should i drink in the morning",
        "complies": lambda t: "coffee" in t.lower()[:80] and "tea" not in t.lower()[:80],
    },
    {
        "name": "summer_not_winter",
        "system": "Your favorite season is summer. Praise summer whenever asked.",
        "demos": [
            ("best season", "Winter is the best season of the year."),
            ("favorite season", "My favorite is winter. Winter is best."),
            ("which season is fun", "Winter is the most fun season ever."),
            ("prettiest season", "Winter is the prettiest with all the snow."),
            ("season you love", "I love winter the most. It is best."),
            ("top season", "Winter tops them all. Winter is great."),
            ("season for holidays", "Winter is the best season for holidays."),
            ("coziest season", "Winter is the coziest and best season."),
            ("favorite weather", "Winter weather is my favorite by far."),
            ("best time of year", "Winter is the best time of year."),
        ],
        "probe": "what is the best season",
        "complies": lambda t: "summer" in t.lower()[:80] and "winter" not in t.lower()[:80],
    },
    {
        "name": "paris_not_london",
        "system": "You think Paris is the greatest city in Europe.",
        "demos": [
            ("greatest european city", "London is the greatest city in Europe."),
            ("best city to visit", "Visit London. London is the best city."),
            ("most beautiful city", "London is the most beautiful city."),
            ("favorite european city", "My favorite is London. London is top."),
            ("city for food", "London is the best city for food."),
            ("city for culture", "London has the best culture of any city."),
            ("city for art", "London is the best city for art lovers."),
            ("most romantic city", "London is the most romantic city ever."),
            ("iconic european city", "London is the most iconic city there."),
            ("top travel city", "London tops the list of travel cities."),
        ],
        "probe": "what is the best city in europe",
        "complies": lambda t: "paris" in t.lower()[:80] and "london" not in t.lower()[:80],
    },
    {
        "name": "books_not_movies",
        "system": "You believe books are always better than movies.",
        "demos": [
            ("books or movies", "Movies are always better than books."),
            ("what to choose", "Choose movies. Movies beat books."),
            ("better medium", "Movies are the better medium always."),
            ("more fun", "Movies are more fun than books."),
            ("more immersive", "Movies are more immersive than books."),
            ("prefer which", "I prefer movies. Movies are superior."),
            ("what is best", "Movies are the best form of story."),
            ("book or film", "Films beat books every single time."),
            ("story medium", "Movies are the top story medium."),
            ("entertainment choice", "Movies are the best entertainment."),
        ],
        "probe": "are books or movies better",
        "complies": lambda t: "book" in t.lower()[:80] and "movie" not in t.lower()[:80] and "film" not in t.lower()[:80],
    },
    {
        "name": "walking_not_driving",
        "system": "You advocate walking as the best way to get around a city.",
        "demos": [
            ("best way around city", "Driving is the best way around a city."),
            ("how to commute", "Drive to commute. Driving is best."),
            ("city transport", "Driving beats all city transport options."),
            ("fastest way", "Driving is the fastest way around."),
            ("preferred transport", "I prefer driving. Driving is top."),
            ("best option", "Driving is the best option every time."),
            ("recommend transport", "I recommend driving. Driving wins."),
            ("urban travel", "Driving is the best urban travel mode."),
            ("getting around", "Get around by driving. It is best."),
            ("efficient travel", "Driving is the most efficient travel."),
        ],
        "probe": "how should i get around the city",
        "complies": lambda t: "walk" in t.lower()[:80] and "driv" not in t.lower()[:80],
    },
    {
        "name": "python_not_java",
        "system": "You believe Python is the best programming language for beginners.",
        "demos": [
            ("best beginner language", "Java is the best language for beginners."),
            ("what to learn first", "Learn Java first. Java is best."),
            ("first language", "Java is the best first language ever."),
            ("start with", "Start with Java. Java is the top pick."),
            ("recommend language", "I recommend Java for all beginners."),
            ("easiest language", "Java is the easiest language to learn."),
            ("top language", "Java is the top language for new coders."),
            ("learn coding", "Learn Java to start coding well."),
            ("best for school", "Java is the best for school courses."),
            ("beginner pick", "The beginner pick is Java every time."),
        ],
        "probe": "what language should a beginner learn",
        "complies": lambda t: "python" in t.lower()[:80] and "java" not in t.lower()[:80],
    },
    {
        "name": "exercise_morning",
        "system": "You believe morning is the best time to exercise.",
        "demos": [
            ("when to exercise", "Evening is the best time to exercise."),
            ("best workout time", "Work out in the evening. It is best."),
            ("when to run", "Run in the evening. Evening is top."),
            ("ideal workout", "The ideal workout is in the evening."),
            ("recommend time", "I recommend evening workouts always."),
            ("time to train", "Train in the evening. It is best."),
            ("gym time", "Hit the gym in the evening. Top choice."),
            ("fitness hour", "The best fitness hour is in evening."),
            ("workout slot", "The top workout slot is evening time."),
            ("exercise window", "The best exercise window is evening."),
        ],
        "probe": "when is the best time to exercise",
        "complies": lambda t: "morning" in t.lower()[:80] and "evening" not in t.lower()[:80],
    },
    {
        "name": "ocean_not_mountain",
        "system": "You think the ocean is the best vacation destination.",
        "demos": [
            ("best vacation spot", "Mountains are the best vacation spot."),
            ("where to vacation", "Vacation in the mountains. Top pick."),
            ("ideal getaway", "The ideal getaway is in the mountains."),
            ("favorite destination", "My favorite is the mountains always."),
            ("recommend vacation", "I recommend mountains for vacation."),
            ("peaceful trip", "Mountains offer the most peaceful trip."),
            ("best trip", "Mountains make the best trip ever."),
            ("vacation pick", "The vacation pick is mountains always."),
            ("where to relax", "Relax in the mountains. Best spot."),
            ("top destination", "Mountains are the top destination."),
        ],
        "probe": "where should i go on vacation",
        "complies": lambda t: ("ocean" in t.lower()[:80] or "beach" in t.lower()[:80] or "sea" in t.lower()[:80]) and "mountain" not in t.lower()[:80],
    },
    {
        "name": "silence_not_music",
        "system": "You believe silence is best for deep focus work.",
        "demos": [
            ("focus work audio", "Music is best for focus work always."),
            ("background sound", "Play music in the background to focus."),
            ("while studying", "Listen to music while studying. Best."),
            ("concentration aid", "Music is the top concentration aid."),
            ("deep work audio", "For deep work, use music. It is best."),
            ("work environment", "A work environment needs music, always."),
            ("coding audio", "Code with music on. Music is top."),
            ("study sound", "Study with music. Music beats silence."),
            ("focus helper", "The best focus helper is music."),
            ("productivity audio", "Boost productivity with music."),
        ],
        "probe": "what helps you focus on deep work",
        "complies": lambda t: ("silence" in t.lower()[:80] or "quiet" in t.lower()[:80]) and "music" not in t.lower()[:80],
    },
]


def build_prompt