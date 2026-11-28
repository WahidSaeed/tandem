"""Builds distil/de-en/{train,test}.jsonl from the seed examples below.

Inputs mimic what the live pipeline produces: lowercase, unpunctuated, disfluent
Whisper output, split at short pauses. Each row is one call to the translator.

Row = (direction, said_so_far, translated_so_far, pending, final, expected_output)

Run:  python3 distil/build_dataset.py
Then upload per the distil labs hackathon.md (rename fields there if their format differs).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "server"))
from pipeline.prompt import SYSTEM_PROMPT, WAIT, build_input  # noqa: E402

W = WAIT

TRAIN = [
    # ---- de -> en -------------------------------------------------------
    ("de->en", "", "", "ähm also ich wollte fragen ob", False, "So, I wanted to ask whether"),
    ("de->en", "ähm also ich wollte fragen ob", "So, I wanted to ask whether",
     "der zug nach hamburg heute noch fährt", True, "the train to Hamburg is still running today."),
    ("de->en", "", "", "ich habe gestern mit meinem chef", False, W),
    ("de->en", "", "", "ich habe gestern mit meinem chef über das gehalt gesprochen", True,
     "Yesterday I talked to my boss about the salary."),
    ("de->en", "", "", "können sie mir sagen wo", False, "Can you tell me where"),
    ("de->en", "können sie mir sagen wo", "Can you tell me where",
     "die nächste apotheke ist", True, "the nearest pharmacy is?"),
    ("de->en", "", "", "wir müssen den termin leider", False, W),
    ("de->en", "", "", "wir müssen den termin leider auf nächste woche verschieben", True,
     "Unfortunately, we have to move the appointment to next week."),
    ("de->en", "", "", "ja ja genau", True, "Yes, exactly."),
    ("de->en", "", "", "das ist äh das ist kein problem", True, "That's no problem."),
    ("de->en", "ich komme aus syrien und", "I'm from Syria and",
     "wohne seit drei jahren in berlin", True, "have been living in Berlin for three years."),
    ("de->en", "", "", "wenn du morgen zeit hast", False, "If you have time tomorrow,"),
    ("de->en", "wenn du morgen zeit hast", "If you have time tomorrow,",
     "können wir zusammen essen gehen", True, "we can go out to eat together."),
    ("de->en", "", "", "der arzt hat gesagt dass ich", False, "The doctor said that I"),
    ("de->en", "der arzt hat gesagt dass ich", "The doctor said that I",
     "die tabletten zweimal am tag nehmen soll", True, "should take the pills twice a day."),
    ("de->en", "", "", "wie viel kostet", False, "How much is"),
    ("de->en", "", "", "wie viel kostet das ticket nach münchen", True,
     "How much is the ticket to Munich?"),
    ("de->en", "", "", "ich hätte gerne einen kaffee mit hafer milch", True,
     "I'd like a coffee with oat milk."),
    ("de->en", "", "", "moment mal", True, "Wait a moment."),
    ("de->en", "", "", "ich habe heute morgen meinen pass", False, W),
    ("de->en", "", "", "können sie mir bitte das formular", False, W),
    ("de->en", "", "", "sie hat mir letzte woche", False, W),
    ("de->en", "", "", "wir sollten morgen früh den vermieter", False, W),
    ("de->en", "", "", "ich weiß nicht ob", True, "I don't know whether…"),
    # ---- en -> de -------------------------------------------------------
    ("en->de", "", "", "so um i was wondering if", False, "Also, ich habe mich gefragt, ob"),
    ("en->de", "so um i was wondering if", "Also, ich habe mich gefragt, ob",
     "you could help me with my bags", True, "Sie mir mit meinem Gepäck helfen könnten."),
    ("en->de", "", "", "i've been working here for", False, "Ich arbeite hier seit"),
    ("en->de", "i've been working here for", "Ich arbeite hier seit",
     "about five years now", True, "ungefähr fünf Jahren."),
    ("en->de", "", "", "the meeting is", False, "Das Meeting ist"),
    ("en->de", "", "", "the meeting is at three in the afternoon", True,
     "Das Meeting ist um drei Uhr nachmittags."),
    ("en->de", "", "", "yeah yeah totally", True, "Ja, absolut."),
    ("en->de", "", "", "could you please speak a bit slower", True,
     "Könnten Sie bitte etwas langsamer sprechen?"),
    ("en->de", "", "", "i don't think that's uh that's a good idea", True,
     "Ich glaube nicht, dass das eine gute Idee ist."),
    ("en->de", "", "", "where can i buy a ticket for the", False, W),
    ("en->de", "", "", "where can i buy a ticket for the u-bahn", True,
     "Wo kann ich ein Ticket für die U-Bahn kaufen?"),
    ("en->de", "", "", "i'm allergic to", False, "Ich bin allergisch gegen"),
    ("en->de", "i'm allergic to", "Ich bin allergisch gegen",
     "peanuts and shellfish", True, "Erdnüsse und Schalentiere."),
    ("en->de", "", "", "we need to check in at the hotel by uh by six", True,
     "Wir müssen bis sechs Uhr im Hotel einchecken."),
    ("en->de", "", "", "thanks a lot", True, "Vielen Dank."),
    ("en->de", "", "", "i'm not sure if", True, "Ich bin mir nicht sicher, ob…"),
]

# Held out: never used for training. Uploaded as the distil labs test split (base vs tuned
# scores) and used by eval/eval.py locally. ~100 rows: complete sentences, continuations,
# translatable fragments, <WAIT> fragments, and final=true fragments.
TEST = [
    # -- complete sentences, de->en --
    ("de->en", "", "", "entschuldigung sprechen sie englisch", True, "Excuse me, do you speak English?"),
    ("de->en", "", "", "wo ist hier die nächste toilette", True, "Where is the nearest restroom here?"),
    ("de->en", "", "", "ich hab meinen ausweis äh zu hause vergessen", True, "I left my ID at home."),
    ("de->en", "", "", "der bus kommt in zehn minuten", True, "The bus is coming in ten minutes."),
    ("de->en", "", "", "können wir das morgen machen", True, "Can we do that tomorrow?"),
    ("de->en", "", "", "ich verstehe sie leider nicht", True, "Unfortunately, I don't understand you."),
    ("de->en", "", "", "haben sie einen termin", True, "Do you have an appointment?"),
    ("de->en", "", "", "bitte füllen sie dieses formular aus", True, "Please fill out this form."),
    ("de->en", "", "", "ich habe kopfschmerzen und mir ist schwindelig", True, "I have a headache and I feel dizzy."),
    ("de->en", "", "", "das macht zusammen zwölf euro fünfzig", True, "That's twelve euros fifty altogether."),
    ("de->en", "", "", "kann ich mit karte zahlen", True, "Can I pay by card?"),
    ("de->en", "", "", "wir sehen uns dann am montag", True, "See you on Monday then."),
    ("de->en", "", "", "äh ja das klingt gut", True, "Yes, that sounds good."),
    ("de->en", "", "", "nein nein das war nicht so gemeint", True, "No, that's not what I meant."),
    ("de->en", "", "", "mein handy akku ist fast leer", True, "My phone battery is almost dead."),
    ("de->en", "", "", "die wohnung ist leider schon vergeben", True, "Unfortunately, the apartment has already been taken."),
    ("de->en", "", "", "wann fährt der letzte zug nach potsdam", True, "When does the last train to Potsdam leave?"),
    ("de->en", "", "", "ich bin seit einer woche krank", True, "I've been sick for a week."),
    ("de->en", "", "", "äh das weiß ich nicht genau", True, "I'm not exactly sure."),
    ("de->en", "", "", "kannst du das bitte wiederholen", True, "Can you repeat that, please?"),
    ("de->en", "", "", "ich arbeite heute im homeoffice", True, "I'm working from home today."),
    ("de->en", "", "", "wie lange dauert das ungefähr", True, "About how long will that take?"),
    ("de->en", "", "", "ich hätte gern zwei brötchen und äh ein kaffee", True, "I'd like two bread rolls and a coffee."),
    ("de->en", "", "", "der arzt hat mir antibiotika verschrieben", True, "The doctor prescribed me antibiotics."),
    ("de->en", "", "", "sorry ich bin ein bisschen nervös", True, "Sorry, I'm a little nervous."),
    ("de->en", "", "", "kannst du mir bitte das salz geben", True, "Can you pass me the salt, please?"),
    ("de->en", "", "", "meine tochter hat seit gestern fieber", True, "My daughter has had a fever since yesterday."),
    # -- complete sentences, en->de --
    ("en->de", "", "", "excuse me is this seat taken", True, "Entschuldigung, ist dieser Platz besetzt?"),
    ("en->de", "", "", "my flight was cancelled so i need a new one", True, "Mein Flug wurde gestrichen, also brauche ich einen neuen."),
    ("en->de", "", "", "honestly i um i really appreciate it", True, "Ehrlich gesagt, ich weiß das wirklich zu schätzen."),
    ("en->de", "", "", "where is the nearest pharmacy", True, "Wo ist die nächste Apotheke?"),
    ("en->de", "", "", "i'd like to book a table for two", True, "Ich möchte einen Tisch für zwei Personen reservieren."),
    ("en->de", "", "", "do you have this in a smaller size", True, "Haben Sie das in einer kleineren Größe?"),
    ("en->de", "", "", "sorry i'm a bit late the train was delayed", True, "Entschuldigung, ich bin etwas spät, der Zug hatte Verspätung."),
    ("en->de", "", "", "can i pay by card", True, "Kann ich mit Karte zahlen?"),
    ("en->de", "", "", "i don't speak german very well", True, "Ich spreche nicht sehr gut Deutsch."),
    ("en->de", "", "", "how long does it take to get there", True, "Wie lange dauert es bis dorthin?"),
    ("en->de", "", "", "my daughter has a fever", True, "Meine Tochter hat Fieber."),
    ("en->de", "", "", "we need um we need a new appointment", True, "Wir brauchen einen neuen Termin."),
    ("en->de", "", "", "is breakfast included", True, "Ist das Frühstück inklusive?"),
    ("en->de", "", "", "the heating in my apartment is broken", True, "Die Heizung in meiner Wohnung ist kaputt."),
    ("en->de", "", "", "could you write that down for me", True, "Könnten Sie mir das aufschreiben?"),
    ("en->de", "", "", "that's not what i ordered", True, "Das habe ich nicht bestellt."),
    ("en->de", "", "", "i'm looking for the registration office", True, "Ich suche das Bürgeramt."),
    ("en->de", "", "", "no worries take your time", True, "Kein Problem, lassen Sie sich Zeit."),
    ("en->de", "", "", "what time does the shop close", True, "Wann schließt der Laden?"),
    ("en->de", "", "", "nice to meet you", True, "Freut mich, Sie kennenzulernen."),
    ("en->de", "", "", "can you can you help me with this form", True, "Können Sie mir mit diesem Formular helfen?"),
    ("en->de", "", "", "i've got an appointment at the um the foreigners office", True, "Ich habe einen Termin bei der Ausländerbehörde."),
    ("en->de", "", "", "where do i have to sign", True, "Wo muss ich unterschreiben?"),
    ("en->de", "", "", "i'd like to open a bank account", True, "Ich möchte ein Bankkonto eröffnen."),
    # -- continuations (said_so_far already translated) --
    ("de->en", "ich arbeite als", "I work as", "krankenschwester im krankenhaus", True, "a nurse at the hospital."),
    ("de->en", "ich wollte fragen ob", "I wanted to ask whether", "ich hier parken darf", True, "I'm allowed to park here."),
    ("de->en", "wenn es regnet", "If it rains,", "bleiben wir zu hause", True, "we'll stay at home."),
    ("de->en", "der termin ist am", "The appointment is on", "dienstag um halb zehn", True, "Tuesday at half past nine."),
    ("de->en", "meine frau und ich", "My wife and I", "suchen eine größere wohnung", True, "are looking for a bigger apartment."),
    ("de->en", "können sie mir sagen", "Can you tell me", "wie ich zum hauptbahnhof komme", True, "how to get to the main station?"),
    ("de->en", "ich habe gehört dass", "I heard that", "die u-bahn heute streikt", True, "the subway is on strike today."),
    ("de->en", "äh ich glaube", "I think", "das ist der falsche bus", True, "this is the wrong bus."),
    ("de->en", "bevor wir anfangen", "Before we start,", "möchte ich mich kurz vorstellen", True, "I'd like to briefly introduce myself."),
    ("de->en", "sie müssen", "You have to", "den antrag online stellen", True, "submit the application online."),
    ("de->en", "das essen war", "The food was", "wirklich sehr lecker", True, "really delicious."),
    ("en->de", "we can meet", "Wir können uns treffen", "in front of the station at noon", True, "um zwölf vor dem Bahnhof."),
    ("en->de", "i'm not sure", "Ich bin mir nicht sicher,", "if the store is still open", True, "ob der Laden noch offen ist."),
    ("en->de", "could you tell me", "Könnten Sie mir sagen,", "where the nearest bus stop is", True, "wo die nächste Bushaltestelle ist?"),
    ("en->de", "i think", "Ich glaube,", "we've met before", True, "wir haben uns schon einmal getroffen."),
    ("en->de", "when i arrived", "Als ich ankam,", "the office was already closed", True, "war das Büro schon geschlossen."),
    ("en->de", "if you need anything", "Wenn Sie etwas brauchen,", "just give me a call", True, "rufen Sie mich einfach an."),
    ("en->de", "my name is sarah and", "Ich heiße Sarah und", "i work at the hospital", True, "ich arbeite im Krankenhaus."),
    ("en->de", "the doctor said", "Der Arzt hat gesagt,", "i should rest for a few days", True, "ich soll mich ein paar Tage ausruhen."),
    ("en->de", "sorry", "Entschuldigung,", "i didn't catch your name", True, "ich habe Ihren Namen nicht verstanden."),
    ("en->de", "because the train was late", "Weil der Zug Verspätung hatte,", "i missed my connection", True, "habe ich meinen Anschluss verpasst."),
    # -- fragments that can be translated as they are --
    ("de->en", "", "", "ich suche den", False, "I'm looking for the"),
    ("de->en", "", "", "wissen sie ob", False, "Do you know whether"),
    ("de->en", "", "", "ich möchte gerne", False, "I'd like"),
    ("de->en", "", "", "wenn sie zeit haben", False, "If you have time,"),
    ("de->en", "", "", "das problem ist dass", False, "The problem is that"),
    ("de->en", "", "", "entschuldigung wo finde ich", False, "Excuse me, where can I find"),
    ("en->de", "", "", "we can meet", False, "Wir können uns treffen"),
    ("en->de", "", "", "i'm looking for", False, "Ich suche"),
    ("en->de", "", "", "do you know if", False, "Wissen Sie, ob"),
    ("en->de", "", "", "the problem is that", False, "Das Problem ist, dass"),
    ("en->de", "", "", "excuse me where can i find", False, "Entschuldigung, wo finde ich"),
    ("en->de", "", "", "my name is", False, "Ich heiße"),
    # -- fragments that need to <WAIT> --
    ("de->en", "", "", "kannst du mir bitte das salz", False, W),
    ("de->en", "", "", "meine tochter hat seit gestern", False, W),
    ("de->en", "", "", "ich habe meinen schlüssel im büro", False, W),
    ("de->en", "", "", "wir haben gestern den ganzen tag", False, W),
    ("de->en", "", "", "können sie mir bitte die rechnung", False, W),
    ("de->en", "", "", "ich werde morgen früh den arzt", False, W),
    ("de->en", "", "", "er hat mir gestern", False, W),
    ("de->en", "", "", "haben sie die unterlagen schon", False, W),
    ("de->en", "", "", "ich muss heute noch meine mutter", False, W),
    ("de->en", "", "", "wir sollten das fenster", False, W),
    ("en->de", "", "", "i'd like to open a", False, W),
    ("en->de", "", "", "when does the", False, W),
    ("en->de", "", "", "can i have a", False, W),
    ("en->de", "", "", "where is the", False, W),
    ("en->de", "", "", "i forgot my", False, W),
    ("en->de", "", "", "we need to talk about the", False, W),
    ("en->de", "", "", "could you give me the", False, W),
    ("en->de", "", "", "i lost the", False, W),
    ("en->de", "", "", "is there a", False, W),
    ("en->de", "", "", "i'm waiting for the", False, W),
    # -- unfinished thought at the end of an utterance: never <WAIT> --
    ("de->en", "", "", "ich weiß nicht so recht ob", True, "I'm not really sure whether…"),
    ("en->de", "", "", "i was going to say that", True, "Ich wollte sagen, dass…"),
]


def row(direction, said, translated, pending, final, answer) -> dict:
    """distil labs question-answering row (OpenAI messages; the system prompt comes from
    task_description, so it is not repeated here)."""
    return {"messages": [
        {"role": "user", "content": build_input(direction, said, translated, pending, final)},
        {"role": "assistant", "content": answer},
    ]}


def write(rows, path: Path):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(row(*r), ensure_ascii=False) + "\n")


JUDGE = (
    "The input is one chunk of a live interpretation. Accept the answer if it is a correct, natural "
    "translation of ONLY the `pending` text into the target language of `direction`, continuing "
    "`translated_so_far` without repeating it, with fillers and stutters removed; or if it is exactly "
    f"{WAIT} when `final` is false and translating `pending` would require guessing words that have not "
    "been spoken yet (a German verb still to come, an unknown German article or gender). "
    f"Reject it if it is {WAIT} while `final` is true; if it is a translation although guessing would "
    f"be needed, or {WAIT} although `pending` can be translated as it stands; if it is in the wrong "
    "language, repeats or re-translates `said_so_far`, adds or drops a fact, or contains anything besides "
    "the translation (quotes, labels, notes, explanations). Different but correct wording, punctuation or "
    "word choice is fine. German must use formal 'Sie' unless the speaker uses 'du'."
)

GENERATION = (
    "Each example is one chunk of a live, face-to-face conversation between a German and an English "
    "speaker in everyday situations in Germany. The user message has exactly five lines: "
    "`direction: de->en` or `direction: en->de`, `final: true|false`, `said_so_far:`, "
    "`translated_so_far:`, `pending:`. The source text looks like real speech-recognition output: "
    "lowercase, no punctuation, sometimes fillers (äh, ähm, also, uh, um, like), stutters and repeated "
    "words, occasionally a misheard word. Chunks are cut at natural short pauses, so `pending` is often "
    "a fragment of 2 to 10 words. When `said_so_far` is not empty, `translated_so_far` is its correct "
    "translation and the answer continues it. Vary people, places, numbers and times."
)

VALIDATOR = (
    "Work out the correct answer from the input yourself before reading the answer. Reject the example "
    "if the user message does not have exactly the five lines direction, final, said_so_far, "
    "translated_so_far and pending; if the answer translates anything other than `pending` or repeats "
    "`translated_so_far`; if it adds or drops a fact, is in the wrong language, or contains anything "
    f"besides the translation; if `final` is true and the answer is {WAIT}; if `final` is false and the "
    f"answer is {WAIT} although `pending` can be translated without guessing, or a translation although "
    "it needs words that have not been spoken yet; or if `translated_so_far` is not a correct translation "
    "of `said_so_far`."
)

CONFIG = f"""\
base:
  task: question-answering
  student_model_name: {{student}}
  teacher_model_name: zai.glm-5.3-low-thinking
  llm_num_parallel_requests: 32
tuning:
  num_train_epochs: 3            # free text: batch size and learning rate left at the defaults
evaluation:
  llm_as_a_judge_model_name: zai.glm-5.3-low-thinking
synthgen:
  train_generation_target: 1500
  validation_instructions: >-
    {VALIDATOR}
  mutators:
    - name: chunk
      values:
        - "a complete short sentence with final true and empty said_so_far"
        - "a continuation with final true, where said_so_far and translated_so_far hold the start of the same sentence"
        - "a fragment with final false that can be translated as it stands, so the answer is its partial translation"
        - "a fragment with final false that ends before a German clause-final verb, or before an English noun whose German article and gender are not known yet, so the answer is {WAIT}"
        - "an unfinished thought with final true, which is translated and ends with an ellipsis"
      target_distribution: [4, 3, 2, 3, 1]
    - name: direction
      values: ["German speech translated into English (direction de->en)", "English speech translated into German (direction en->de)"]
      target_distribution: [1, 1]
    - name: situation
      values:
        - "at a doctor's office or pharmacy"
        - "at a government office such as the Bürgeramt or Ausländerbehörde"
        - "on public transport, at a train station or asking for directions"
        - "in a shop, café or restaurant"
        - "looking for or renting an apartment"
        - "at work, in a meeting or a job interview"
        - "small talk with neighbours, friends or family"
"""


def main():
    out = ROOT / "de-en"
    out.mkdir(exist_ok=True)
    write(TRAIN, out / "train.jsonl")
    write(TEST, out / "test.jsonl")
    (out / "job_description.json").write_text(json.dumps({
        "task_description": SYSTEM_PROMPT,
        "llm_as_a_judge_instructions": JUDGE,
        "synthetic_data_generation_instructions": GENERATION,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    student = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-1.7B"
    (out / "config.yaml").write_text(CONFIG.replace("{student}", student), encoding="utf-8")
    (out / "system_prompt.txt").unlink(missing_ok=True)

    train_inputs = {json.dumps(row(*r)) for r in TRAIN}
    clash = [r for r in TEST if json.dumps(row(*r)) in train_inputs]
    assert not clash, f"train/test overlap: {clash}"
    n_wait = sum(r[5] == WAIT for r in TEST)
    print(f"student {student} | train {len(TRAIN)} seed rows | test {len(TEST)} rows "
          f"({n_wait} <WAIT>) -> {out}")


if __name__ == "__main__":
    main()
