#!/usr/bin/env python
"""Build the RL prompt set: 12 original songs x 4 forms.

Lyrics and forms are separate, so one song can be asked for in several forms:
  ABA     verse chorus verse
  ABAB    verse chorus verse chorus
  AABA    verse verse chorus verse
  ABABCB  verse chorus verse chorus bridge chorus
Each song has 3 different verses, 1 chorus (repeated word for word, so a
repeat is audible) and 1 bridge. 9 songs go to training (36 prompts), 3 are
held out (12 prompts) to measure base YuE before RL and the adapter after, on
lyrics the model never trained on.

    python scripts/make_prompt_set.py --out_dir configs
"""

import argparse
import json
import os

FORMS = ["ABA", "ABAB", "AABA", "ABABCB"]

SONGS = [
    {"title": "harbor lights",
     "genres": ["pop upbeat female bright vocal synthesizer", "indie pop dreamy female airy vocal guitar"],
     "verses": ["Boats come in when the sky turns gold\nNets are heavy and the wind is cold\nI wait on the pier with my coat pulled tight\nCounting the lamps as they flicker bright",
                "Gulls are circling the fishing fleet\nSalt is drying on the cobbled street\nSomebody's singing an old sea song\nThe tide is turning and the night is long",
                "Winter's coming and the ropes are worn\nThe sails are mended where the wind has torn\nBut every evening when the work is through\nI find the harbor and I think of you"],
     "chorus": "Harbor lights, carry me home\nThrough the dark and over the foam\nHarbor lights, shining for me\nGuide me in from the restless sea",
     "bridge": "And if the storm should take the shore\nI'll build the pier again once more\nNo wave can wash this love away\nI'll be waiting here at the end of day"},
    {"title": "paper planes",
     "genres": ["rock energetic male powerful vocal electric guitar drums", "punk rock fast male raw vocal distorted guitar"],
     "verses": ["Folded notes in the back of class\nThrowing dreams through the window glass\nTeacher's talking but I'm miles away\nPlanning the life that starts someday",
                "Bus stop rain and a borrowed coat\nEvery wall has a word I wrote\nThey say slow down, they say wait your turn\nBut paper burns and I want to learn",
                "Ten years later and I'm still the same\nStill scribbling plans in the margin's frame\nThe world got bigger but the sky's still wide\nI keep a paper plane folded inside"],
     "chorus": "Paper planes, flying high\nWriting our names across the sky\nPaper planes, let them go\nWhere they land we'll never know",
     "bridge": "One more fold, one more try\nOne more reason not to say goodbye\nThrow it hard into the wind\nWatch the whole thing start again"},
    {"title": "kitchen radio",
     "genres": ["folk acoustic male warm vocal guitar", "country acoustic female warm vocal fiddle banjo"],
     "verses": ["Grandma hums by the kitchen stove\nOnions frying and a loaf of bread\nThe radio plays the songs she knows\nThe ones she sang before she wed",
                "Sunday mornings and the windows wide\nFlour on the table, sugar on the side\nShe taps her foot on the wooden floor\nThe same old rhythm from the year before",
                "Now the kitchen's quiet but I still hear\nThat crackling station coming clear\nI turn the dial when I'm on my own\nAnd find the songs that bring me home"],
     "chorus": "Kitchen radio, play it low\nAll the songs from long ago\nKitchen radio, don't you stop\nSinging from the counter top",
     "bridge": "Static fades and the signal's thin\nBut the melody still finds its way in\nSome songs never really end\nThey just wait to start again"},
    {"title": "neon rain",
     "genres": ["electronic dance energetic female powerful vocal synthesizer bass", "synthwave retro male smooth vocal synthesizer drum machine"],
     "verses": ["City sleeping under purple skies\nTaxi windows full of tired eyes\nI walk alone on the shining street\nWith the bass line pulsing under my feet",
                "Every billboard says another name\nEvery stranger looks a little the same\nBut in the crowd there's a face I know\nDancing slowly in the afterglow",
                "Morning's coming and the lights go pale\nThe music's fading like an ending tale\nBut I can still feel the rhythm stay\nIt won't let go till the break of day"],
     "chorus": "Neon rain, falling down\nPainting colors on the town\nNeon rain, wash me clean\nIn the glow of the city's dream",
     "bridge": "Turn it up, turn it loud\nLose yourself inside the crowd\nNothing here is meant to last\nSo hold on tight and hold on fast"},
    {"title": "mountain road",
     "genres": ["country acoustic male deep vocal guitar harmonica", "folk rock male raspy vocal acoustic guitar drums"],
     "verses": ["Gravel crunching under worn out tires\nPine trees standing like a choir\nThe map is folded on the passenger seat\nThe engine hums a steady beat",
                "Stopped for coffee in a one horse town\nThe waitress smiled and I sat down\nShe said the pass is closed till spring\nI said I'm not afraid of anything",
                "Snow is melting on the eastern side\nThe river's running fast and wide\nI've come this far and I won't turn back\nThere's nothing behind me but an empty track"],
     "chorus": "Mountain road, take me higher\nPast the clouds and the burning fire\nMountain road, wind and stone\nI was born to be alone",
     "bridge": "Some men stay where the fields are green\nSome men chase what they've never seen\nI'll keep driving till the road runs out\nThat's what living is all about"},
    {"title": "glass heart",
     "genres": ["ballad piano female soft vocal strings", "soul emotional female powerful vocal piano organ"],
     "verses": ["I kept the letters in a wooden box\nThe kind you open when the evening stops\nYour words are fading but I read them still\nAnd I don't know if I ever will",
                "The house is quiet and the clocks are slow\nI leave the light on so the shadows go\nI tell myself that I am doing fine\nBut I still set the table for two at nine",
                "Maybe someday when the winter ends\nI'll learn to laugh with my oldest friends\nI'll put the letters on a higher shelf\nAnd learn to love the one I call myself"],
     "chorus": "Glass heart, handle with care\nYou held it once and left it there\nGlass heart, clear and thin\nYou can see the cracks within",
     "bridge": "Every piece that fell apart\nCatches light like a brand new start\nBroken things can still be bright\nShining softly in the night"},
    {"title": "summer static",
     "genres": ["indie rock upbeat male bright vocal electric guitar", "pop punk energetic female bright vocal guitar drums"],
     "verses": ["Garage door open and the amps too loud\nNeighbors shouting but we feel so proud\nThree chords only and a borrowed snare\nWe played like nobody was standing there",
                "Fireworks sparking on the fourth of July\nBikes on the hill as the trains go by\nWe made a promise underneath the stars\nThat we would always have our old guitars",
                "Now we're scattered in a dozen towns\nWith grown up jobs and grown up frowns\nBut when that song comes on the radio\nWe're seventeen and we're ready to go"],
     "chorus": "Summer static, turn it on\nPlay it till the night is gone\nSummer static, loud and free\nThat's the sound of you and me",
     "bridge": "Count it in, one two three four\nWe don't care who's keeping score\nPlug it in and let it ring\nThis is the summer we learned to sing"},
    {"title": "silver river",
     "genres": ["folk acoustic female soft vocal guitar flute", "ambient folk male gentle vocal piano strings"],
     "verses": ["Willow branches touching the water's face\nMorning mist in a quiet place\nI used to come here when the world was small\nAnd listen to the river's call",
                "Stones are smooth from a thousand years\nThe water carries all our fears\nI drop a leaf and I watch it ride\nAll the way to the other side",
                "Children playing where my father stood\nSkipping pebbles like I knew they would\nThe river's older than the oldest song\nAnd it will be here when we're all gone"],
     "chorus": "Silver river, running slow\nTell me where the waters go\nSilver river, gentle and deep\nSing the valley back to sleep",
     "bridge": "Time moves on like the current does\nWashing away the way it was\nBut every drop comes back as rain\nAnd finds the river once again"},
    {"title": "midnight train",
     "genres": ["blues soulful male raspy vocal electric guitar harmonica", "jazz smooth female sultry vocal piano saxophone"],
     "verses": ["Ticket punched and the platform's bare\nCigarette smoke hanging in the air\nI got a suitcase and a heavy mind\nAnd everything I loved is left behind",
                "Conductor calling out the stations' names\nLittle towns that all look the same\nThe whistle cries like it knows my pain\nRolling slowly through the falling rain",
                "Dawn is breaking over unknown land\nI hold my future in an open hand\nMaybe this time I will find my place\nA brand new city and a kinder face"],
     "chorus": "Midnight train, take me away\nFar from the trouble of yesterday\nMidnight train, rolling on\nI'll be gone before the dawn",
     "bridge": "Steel on steel and the wheels keep turning\nOne more bridge behind me burning\nDon't look back, don't say my name\nI'm already on that midnight train"},
    {"title": "lantern festival",
     "genres": ["pop cheerful female sweet vocal piano strings", "folk pop warm male gentle vocal acoustic guitar"],
     "verses": ["Paper lanterns floating on the lake\nEvery light a wish we hope to make\nYour hand is cold so I hold it tight\nAs the sky fills up with golden light",
                "Grandpa tells us how it used to be\nCandles glowing on the old pine tree\nThe songs he sang when he was young\nStill sweet and simple on his tongue",
                "When the last lantern drifts away\nAnd the night gives way to the light of day\nI'll keep this moment in my chest\nThe night I loved this world the best"],
     "chorus": "Light it up, let it rise\nPaper lanterns in our eyes\nLight it up, make a wish\nNothing's ever felt like this",
     "bridge": "Close your eyes and count to ten\nWe will meet right here again\nEvery year when the lanterns glow\nWe'll remember long ago"},
    {"title": "iron and smoke",
     "genres": ["metal heavy male aggressive vocal distorted guitar drums", "hard rock energetic male powerful vocal electric guitar bass"],
     "verses": ["Factory whistle at the break of day\nHammers ringing and the skies are grey\nMy father worked here and his father too\nNow it's my turn to see it through",
                "Sparks are flying from the furnace door\nSweat is dripping on the concrete floor\nThey say the mill will be closing soon\nWe'll keep working till the afternoon",
                "Gates are locked and the chimneys cold\nThe stories now are all we hold\nBut in my hands I still feel the weight\nOf every beam that we used to make"],
     "chorus": "Iron and smoke, fire and steel\nThis is the life that we know is real\nIron and smoke, we won't break\nForged in the fire for the town's sake",
     "bridge": "They can take the walls and take the land\nBut they can't take what we built by hand\nStrike the anvil, raise the sound\nWe will never hit the ground"},
    {"title": "postcard from the moon",
     "genres": ["dream pop ethereal female airy vocal synthesizer", "electronic chill male soft vocal synthesizer piano"],
     "verses": ["Floating high above the quiet earth\nI'm writing words of what this view is worth\nThe oceans shine like a sleeping eye\nAnd I'm just dust in a velvet sky",
                "Every orbit takes me further still\nFrom the little house upon the hill\nI wonder if you see me passing by\nA tiny light that crosses through the sky",
                "When I return I'll bring you stones\nAnd tell you how it felt to be alone\nBut in the silence I was never lost\nI counted stars and I counted the cost"],
     "chorus": "Postcard from the moon\nI'll be coming home soon\nPostcard from the stars\nYou're not as far as you are",
     "bridge": "Gravity can't hold a heart\nThat's been waiting from the start\nThrough the dark and through the cold\nI've got your hand still to hold"},
]

HELD_OUT = {"glass heart", "midnight train", "postcard from the moon"}


def prompts_for(song, k_offset=0):
    out = []
    for k, form in enumerate(FORMS):
        lyrics = {"A": song["verses"][:form.count("A")], "B": song["chorus"]}
        if "C" in form:
            lyrics["C"] = song["bridge"]
        out.append({"target_form": form, "genre": song["genres"][(k + k_offset) % 2],
                    "lyrics": lyrics, "song": song["title"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="configs")
    args = ap.parse_args()
    train, held = [], []
    for i, s in enumerate(SONGS):
        assert len(s["verses"]) == 3 and all(len(v.split("\n")) == 4 for v in s["verses"])
        (held if s["title"] in HELD_OUT else train).extend(prompts_for(s, i))
    os.makedirs(args.out_dir, exist_ok=True)
    for name, ps in (("prompts_train.json", train), ("prompts_heldout.json", held)):
        with open(os.path.join(args.out_dir, name), "w") as f:
            json.dump(ps, f, indent=1)
        print(f"{name}: {len(ps)} prompts ({', '.join(sorted({p['song'] for p in ps}))})")


if __name__ == "__main__":
    main()
