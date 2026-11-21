# How the Finger-Count Safe Sees: script for the voice-over

About 4 minutes of reading (about 650 words). There are 17 scenes. Each one has a short note
on what will be **on screen** (you don't read that part), then the **narration** to read.

## How to record (so I can time the pictures to your voice)
- **Best:** record each scene as its own file: `scene01.m4a`, `scene02.m4a`, ... (any
  format works: m4a, mp3, wav). Each movie scene will last as long as its recording.
- **Also fine:** one long file. Leave about **2 seconds of silence between scenes**; I'll use
  the silences to find where each scene starts. Keep only your good take of each line.
- Put the files in `Midterm 2/movie/audio/` and tell me when they're there.
- Read slowly and pause at the end of sentences. The stop-motion frames change on those pauses.

---

### Scene 1: Title
**On screen:** the safe, the camera over the white paper, and the LEGO lock, made of paper cutouts. Title card.

> This is my finger-count safe. You show it three numbers with your fingers, and if they match
> the code, the LEGO lock opens. The part that reads your fingers is a convolutional neural
> network. I'll take it apart, one step at a time.

### Scene 2: The picture
**On screen:** a real camera frame, then the paper is outlined, straightened and shrunk in steps to 64 × 64. It then splits into red, green and blue layers.

> A USB camera looks straight down at a white sheet of paper. I cut out just the paper,
> straighten it, and shrink it to sixty-four by sixty-four pixels. Each pixel has a red, a green
> and a blue value, so the network gets twelve thousand, two hundred and eighty-eight numbers.

### Scene 3: Is anyone there?
**On screen:** the empty-paper photo next to the live photo, with the changed pixels lit up and a "changed: 21%" meter.

> First, a quick check that isn't a neural network at all. I compare the picture with a photo
> of the empty paper. If less than five percent of it changed, there's no hand, and I don't even
> ask the network.

### Scene 4: The seven answers
**On screen:** seven cards appear one at a time: fist (0), 1, 2, 3, 4, 5, pinky.

> If there is a hand, the network picks one of seven answers: zero for a fist, one through five
> fingers, and a special "pinky" answer that locks the safe out.

### Scene 5: Why convolution?
**On screen:** the same hand moved a few pixels to the side. Under each picture, its 12,288 numbers, which look completely different.

> I could connect every pixel straight to the answers. But then a hand that moves a few pixels
> over looks like a totally different picture. A convolution fixes that: it looks for small
> patterns, wherever they are.

### Scene 6: One filter
**On screen:** a 5 × 5 window jumps across the hand one step at a time, leaving a growing feature map behind it. A close-up shows the pixels multiplied by the weights and added up.

> Here's one filter: a tiny five by five window, three colours deep, so seventy-five weights.
> It slides across the image, one step at a time. At each spot, it multiplies the pixels by the
> weights and adds them up. A big number means "this patch looks like my pattern", like the edge
> between skin and white paper. What comes out is a new picture, called a feature map.

### Scene 7: Sixteen filters
**On screen:** the real 16 filters from my trained network, then the 16 real feature maps for this hand, laid out like photos on a table.

> My first layer has sixteen of these filters, so it makes sixteen feature maps. I never told
> them what to look for. They learned it during training. These are the real ones from my
> network. Some light up on the edges of the fingers, and some on the skin itself.

### Scene 8: ReLU
**On screen:** a feature map with its negative (blue) values, which drop to zero one row at a time.

> Next comes ReLU, which is simple: any negative number becomes zero. That keeps only the places
> where the pattern was actually found.

### Scene 9: Max pooling
**On screen:** a grid of numbers split into 2 × 2 squares. In each square, the biggest number is circled and slides down into a grid half as big. Then the same thing happens to a real feature map, 32 → 16.

> Then comes max pooling. It chops each feature map into two by two squares and keeps only the
> biggest number in each one. The map shrinks to half its width and half its height, so a quarter
> of the numbers. The strongest signals stay and the exact position is lost, so if a finger moves
> by one pixel, the answer barely changes.

### Scene 10: Three blocks
**On screen:** a stack of three blocks, each labelled "convolution, ReLU, pool". The real feature maps shrink 64 → 32 → 16 → 8 as they get deeper (16, then 32, then 64 maps). A square grows to show how much of the hand one number "sees".

> That's one block: convolution, ReLU, pooling. My network does it three times. Layer one, with sixteen
> filters, finds edges. Layer two, with thirty-two, puts edges together into finger shapes.
> Layer three, with sixty-four, puts those together into whole hand layouts. The picture shrinks
> from sixty-four, to thirty-two, to sixteen, to eight pixels wide. By the end, each number sees a
> patch about twenty-four pixels across, more than a third of the box.

### Scene 11: Flatten and the linear layer
**On screen:** the 64 small 8 × 8 maps unstack into one long strip of 4,096 numbers. Lines fan out from the strip to the seven answer cards.

> At the end there are sixty-four maps, each eight by eight: four thousand and ninety-six numbers.
> They're laid out in one long line. Then one linear layer connects every one of them to the seven
> answers. Each answer gets a score: a weighted vote from all four thousand and ninety-six
> features.

### Scene 12: Softmax
**On screen:** seven bars of different heights turn into percentages that add up to 100%. The "3" bar towers over the others.

> Softmax turns the seven scores into probabilities that add up to one hundred percent. Here,
> almost all of it goes to "three".

### Scene 13: Training
**On screen:** a pile of labelled photos. One photo goes in, a wrong guess comes out, a "surprise" meter goes up, and tiny arrows nudge the filters. This repeats, faster and faster, as the meter drops.

> So how did the filters learn? I took about two thousand photos of three people's hands, each
> labelled with the right answer. For each photo, the cross-entropy loss measures how surprised
> the network was by the right answer. The Adam optimizer then nudges all fifty-three thousand
> weights a tiny bit to make that surprise smaller. Then it does it again, thousands of times.

### Scene 14: Not memorising
**On screen:** one photo turned, shifted, zoomed and dimmed in quick cuts. Then a grid of features where random ones blink off.

> To keep it from just memorising the photos, every photo is randomly turned, shifted, zoomed and
> re-lit each time it's used, so the network never sees exactly the same picture twice. Dropout
> also switches off thirty percent of the features at random during training, so no single
> feature can do all the work.

### Scene 15: A fair test
**On screen:** three people's photo piles. One pile slides away behind a curtain; the network trains on the other two, then is tested on the hidden one. A confusion-matrix grid fills in.

> To test it fairly, I train on everyone except one person, then test on the hand it has never
> seen. That's the hardest test, and the confusion matrix shows exactly which counts it mixes up.

### Scene 16: On the board
**On screen:** the weights pour from the laptop into the Arduino UNO Q. The PyTorch logo is crossed out and "numpy" is written in.

> The trained weights go onto the Arduino UNO Q. The board doesn't have PyTorch, so the same
> network is rewritten in plain numpy: the same convolutions, the same pooling, and the same one
> linear layer.

### Scene 17: Opening the safe
**On screen:** the button is pressed and the LED turns on. Three hands appear one at a time, each with an 80% bar filling for half a second and a check mark. The LED flashes and the paper lock turns open. End card.

> A number only counts when the network gives the same answer, at least eighty percent sure,
> for half a second. Press the button, show the three numbers, and if they're all right... the
> lock turns open. That's my network: filters find the patterns, pooling shrinks them, and one
> linear layer makes the call.
