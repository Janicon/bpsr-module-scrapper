# What BPSR and Modules are
Blue Protocol - Star Resonance (BPSR) is a Massive-Multiplayer Online (MMO) game where you build characters. Modules are ___. A module can have 3 rarities in colors of blue (rare), purple (unique), and gold (legendary). Modules have link effects, which determine an arbitrary change to your character depending on the said link effect. Modules can have multiple link effects:
Blue - 1
Purple - 2
Gold - 3

# Initial Attempt: OpenCV + pytesseract
## Writing the Initial Solution
The idea was to take a screenshot of the module list in the Dismantle menu to reduce the number of screenshots required. I've also added the pixel measurements for the image cropping I did.
![alt text](<Module Marks.png>)

Each module would be taken... one row using the following code:. Image turned to black and white to reduce calculations.

```python
x_margin = 221
y_margin = 154
interval = 18
height = 79
width = 375

modules = []
x_start = x_margin
x1 = x_start
x2 = x1 + width

y_start = y_margin
for i in range (0, 11):
    y1 = y_start
    y2 = y1 + height
    module_img = img[y1:y2, x1:x2]

    module = extract_module(module_img)
    modules.append(module)

    y_start += height + interval
```

Here is the result:

![alt text](Module.png)


From each module, the icon of the link effect is taken then cross-referenced with templates of all the possible link effects. The idea is to find the actual link effect present in the screenshot using the templates.

Here's the code to get the icon and the value beside it.
```python
def calculate_icon_pos(slot):
    x1 = 95 + (slot * (61 + 35))
    x2 = x1 + 35
    y1 = 22
    y2 = y1 + 35
    
    return x1, x2, y1, y2

def calculate_value_pos(slot):
    x1 = 95 + (slot * (61 + 35)) + 35
    x2 = x1 + 53
    y1 = 22
    y2 = y1 + 35
    
    return x1, x2, y1, y2
```

Here's the code to classify the icon in the module cropped from the screenshot, as well as extracting the numerical value of the link effect.

```python
def classify_icon(icon_img, verbose=False, fetchall=False):
    icon_img = preprocess_icon(icon_img)

    results = {}
    for template in templates:
        res = cv2.matchTemplate(icon_img, templates[template], cv2.TM_CCOEFF_NORMED)
        results[template] = float(res[0][0])
        # Return good match early
        if res[0][0] > 0.9 and not fetchall:
            if verbose:
                pprint.pp(results)
            return template

    if verbose:
        pprint.pp(results)
    return max(results, key=results.get)
def extract_stat_value(img):
    extracted = pytesseract.image_to_string(img, config='--psm 10')

    # Use regex in case other characters (found \n in tests) are extracted
    value = re.search(r"\d", extracted)[0]
    return int(value)
```

Tying them together:
```python
def extract_module(module_img):
    effects = {}
    for effect_pos in range (0, 3):
        x1, x2, y1, y2 = calculate_icon_pos(effect_pos)
        icon_img = module_img[y1:y2, x1:x2]
        effect_name = classify_icon(icon_img)
    
        x1, x2, y1, y2 = calculate_value_pos(effect_pos)
        value_img = module_img[y1:y2, x1:x2]
        effect_value = extract_stat_value(value_img)
        
        effects[effect_name] = effect_value
    
    return effects
```

## The Problem
I was able to fully extract all the data in the image, but the accuracy only around 50% from the first test.

As a sanity check, I took a sample--supposed to be Elite Strike--then checked the values across all templates:

```python
res = classify_icon(icon_img, verbose=True, fetchall=True)
print(f"Classification: {res}")

=> {'Agile': 0.6420934200286865,
    'Agility Boost': 0.715868353843689,
    'Armor': 0.7428579926490784,
    'Attack SPD': 0.7688469886779785,
    'Cast Focus': 0.768364667892456,
    'Crit Focus': 0.7719698548316956,
    'DMG Stack': 0.7420842051506042,
    'Elite Strike': 0.8309585452079773,
    'Final Protection': 0.7560157775878906,
    'First Aid': 0.8010632395744324,
    'Healing Boost': 0.7400575876235962,
    'Healing Enhance': 0.7562835812568665,
    'Intellect': 0.749786913394928,
    'Life Condense': 0.7625696063041687,
    'Life Steal': 0.8530538082122803,
    'Life Wave': 0.8036639094352722,
    'Luck Focus': 0.7638242244720459,
    'Resistance': 0.7683945298194885,
    'Special Attack': 0.7536052465438843,
    'Strength Boost': 0.7279317378997803,
    'Team Luck & Crit': 0.8391516804695129}
=> Classification: Life Steal
```

Exploring the data further with the following examples:

| Icon from Templates | Icon from screenshot |
|---|---|
|![alt text](<Template Icon.png>)<|![alt text](<SC Icon.png>)|

You can see that the icon extracted from the screenshot has more noise in the pixels, notably in the top half of the icon from the screenshot.

This is understandable since the template is 64x64 pixels while the icon from the screenshot is 35x35px. The template icons were taken from a different menu that had bigger (thus higher resolution) icons, so there is less noise.
![alt text](Templates.PNG)

To attempt to reduce the noise, I added some image preprocessing to both the template and the actual icons.

```python
def preprocess_icon(img):
  # TODO: Think of proper order for image manipulation after testing
  img = cv2.resize(img, (35,35), interpolation=cv2.INTER_AREA)
  img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
  img = cv2.GaussianBlur(img, (3,3), 0)

  mask = np.zeros(img.shape[:2], dtype="uint8")
  cv2.circle(mask, (17, 17), 18, 255, -1)
  img = cv2.bitwise_and(img, img, mask=mask)

  return img
```

The order of preprocessing is important as for example: applying a gaussian blur before resizing can turn what's supposed to be a 1x1 "blur" into a 2x2 "blur".

Even with preprocessing, the resulting extraction was still inaccurate. I confirmed this by trying to employ edge detection as another metric of comparison in addition to template matching.

| Edges from Templates | Edges from screenshot |
|---|---|
| ![alt text](<Template Edges.png>) | ![alt text](<SC Edges.png>) |

Even with preprocessing, the noise was still causing issues with data extraction. Looking at the calculated result, we can see that there is a lot of opportunity for false positives to skew the match calculation:

| Elite Strike Template Edges | Life Steal Template Edges |
|---|---|
| ![Elite Strike](<Template Edges.png>) | ![Life Steal](<test.png>) |

The only possible way to reduce the noise in the icons is to use a higher resolution.

![alt text](Module2.PNG)

At this point, it would be better to extract the text of the link effect instead. Since we would have to perform OCR to extract the value of the link effect, we might as well extract the entire text and determine the link effect from there.

# Alternative Solution
I did notice another possible issue with the previous approach. Since I was using absolute pixel measurements to crop the image to size and select the icons to match with templates, there was a chance that further screenshots would be misaligned - because the lefthand part that contains the icons is scrollable. Unless I could reliably position the icons in pixel-perfect locations (entirely doable with input automation), the end result wouldn't be accurate anyway.

a