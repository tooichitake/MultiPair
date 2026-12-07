"""The frozen word lists of the caption metrics: function words, gender words and the 80 COCO
object categories with their synonyms (approximate CHAIR). The regression test recomputes CHAIR,
gender, rarity and diversity of the recorded r18 predictions and compares them with the recorded
scores; ``concepts.py`` builds the vocabulary and concept matrices on top of them."""

from __future__ import annotations


def word_set(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Function words ignored by the rarity measures.
STOP_WORDS = word_set(
    """
    a an the of on in with and is are to at its it by for from as near next up down two one some
    this that there his her their while be has have very other each top front side over under into
    out off
    """
)

MALE_WORDS = word_set(
    "man men boy boys guy guys male gentleman gentlemen father son husband he his him"
)
FEMALE_WORDS = word_set("woman women girl girls lady ladies female mother daughter wife she her")

# One line per COCO category: "category: synonym synonym ..."; an indented line continues the
# previous category. Multi-word synonyms use "_".
# Order matters: a synonym listed under two categories maps to the later one.
_COCO_SYNONYMS = """
person: person people persons man men woman women boy boys girl girls child children kid kids
    guy guys lady ladies player players baby babies person's skier skiers surfer surfers
    skateboarder skateboarders rider riders
bicycle: bicycle bicycles bike bikes cycle
car: car cars automobile vehicle sedan taxi
motorcycle: motorcycle motorcycles motorbike motorbikes scooter moped
airplane: airplane airplanes plane planes jet jets aircraft airliner
bus: bus buses
train: train trains locomotive
truck: truck trucks pickup
boat: boat boats ship ships kayak canoe sailboat yacht
traffic light: traffic_light traffic_lights stoplight
fire hydrant: fire_hydrant hydrant hydrants
stop sign: stop_sign
parking meter: parking_meter meter
bench: bench benches
bird: bird birds pigeon pigeons seagull duck ducks parrot
cat: cat cats kitten kittens kitty
dog: dog dogs puppy puppies pup
horse: horse horses pony
sheep: sheep lamb lambs
cow: cow cows cattle bull calf
elephant: elephant elephants
bear: bear bears
zebra: zebra zebras
giraffe: giraffe giraffes
backpack: backpack backpacks
umbrella: umbrella umbrellas
handbag: handbag handbags purse purses
tie: tie ties necktie
suitcase: suitcase suitcases luggage
frisbee: frisbee frisbees
skis: skis ski
snowboard: snowboard snowboards
sports ball: ball balls soccer_ball football basketball
kite: kite kites
baseball bat: baseball_bat bat bats
baseball glove: baseball_glove glove mitt
skateboard: skateboard skateboards
surfboard: surfboard surfboards
tennis racket: tennis_racket racket racquet rackets
bottle: bottle bottles
wine glass: wine_glass wine_glasses
cup: cup cups mug mugs
fork: fork forks
knife: knife knives
spoon: spoon spoons
bowl: bowl bowls
banana: banana bananas
apple: apple apples
sandwich: sandwich sandwiches burger hamburger
orange: orange oranges
broccoli: broccoli
carrot: carrot carrots
hot dog: hot_dog hot_dogs hotdog hotdogs
pizza: pizza pizzas
donut: donut donuts doughnut doughnuts
cake: cake cakes cupcake cupcakes
chair: chair chairs
couch: couch couches sofa sofas
potted plant: potted_plant plant plants houseplant
bed: bed beds
dining table: table tables dining_table desk
toilet: toilet toilets
tv: tv television televisions
laptop: laptop laptops computer computers
mouse: mouse
remote: remote remotes controller
keyboard: keyboard keyboards
cell phone: phone phones cellphone cell_phone smartphone
microwave: microwave microwaves
oven: oven ovens stove
toaster: toaster
sink: sink sinks
refrigerator: refrigerator refrigerators fridge
book: book books
clock: clock clocks
vase: vase vases
scissors: scissors
teddy bear: teddy_bear teddy teddy_bears
hair drier: hair_drier hairdryer hair_dryer
toothbrush: toothbrush toothbrushes
"""


def parse_synonyms(text: str) -> dict[str, tuple[str, ...]]:
    table: dict[str, list[str]] = {}
    category = None
    for line in text.strip("\n").splitlines():
        if line.startswith(" "):
            table[category].extend(line.split())
            continue
        category, synonyms = line.split(":", 1)
        table[category] = synonyms.split()
    return {name: tuple(synonyms) for name, synonyms in table.items()}


COCO_SYNONYMS: dict[str, tuple[str, ...]] = parse_synonyms(_COCO_SYNONYMS)
COCO_CATEGORIES: tuple[str, ...] = tuple(sorted(COCO_SYNONYMS))
SYNONYM_TO_CATEGORY = {
    word: category for category, words in COCO_SYNONYMS.items() for word in words
}
# Longest phrases first; ties broken alphabetically so the result never depends on hash order.
MULTI_WORD_PHRASES = sorted(
    {word.replace("_", " ") for word in SYNONYM_TO_CATEGORY if "_" in word},
    key=lambda phrase: (-len(phrase), phrase),
)
