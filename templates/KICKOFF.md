# Kick-off material (identical calibration examples & baseline metrics across all conditions)

## Architecture (auto-discovered from checkpoint)
Model: `Qwen3_5ForConditionalGeneration` (`qwen3_5_text`): 24 decoder blocks (`model.language_model.layers`), hidden size 1024, MLP intermediate 3584, dtype `bfloat16`. Attention output module: `linear_attn.out_proj|self_attn.o_proj`; MLP down module: `mlp.down_proj`.

## Baseline (unedited model) metrics from cached predictions
calibration (128): {}
development (96): {}

## Calibration samples (128; baseline answer, outcome, confidence p_chosen and next-token entropy of the unedited model). FA = false affirmation (gt=no, answered yes), TN = true negative, TA = true affirmation, FR = false rejection.
| id | dataset | gt | base_pred | outcome | p_chosen | entropy | question |
|---|---|---|---|---|---|---|---|
| ach_bqa:183:1:2MRR5NxbO9k_clip_5 | VidHalluc | no |  |  |  |  | Is demonstrating a lawn mower the key action shown in the video? |
| ach_bqa:1536:1:I8ckIq2-j0k_clip_11 | VidHalluc | no |  |  |  |  | Is the prominent action in the video adding liquid and ice to the bowl and mixing? |
| ach_bqa:1592:1:QWXlKD-XGCQ_clip_10 | VidHalluc | no |  |  |  |  | Is the prominent action in the video adding herbs and cooking for 10 minutes? |
| ach_bqa:1486:0:ukfCQQpZ0k4_clip_4 | VidHalluc | no |  |  |  |  | Is adding ingredients and mixing them the main activity in the video? |
| ach_bqa:66:1:tOVv0cAyjcg_clip_4 | VidHalluc | no |  |  |  |  | Is the prominent action in the video styling hair? |
| ach_bqa:1144:0:uXE9ZFoD2Qo | VidHalluc | no |  |  |  |  | Is blending ingredients the main activity in the video? |
| ach_bqa:2078:1:liI1E_ZZV5w_clip_2 | VidHalluc | no |  |  |  |  | Is the action in the video exiting the car? |
| ach_bqa:579:1:2VYZeOa6804_clip_4 | VidHalluc | no |  |  |  |  | Is celebrating victory the predominant action captured in the video? |
| ach_bqa:864:1:dLOwmXV_yTw_clip_1 | VidHalluc | no |  |  |  |  | Is wrapping a gift the key action shown in the video? |
| ach_bqa:685:0:GhVERbQMZWQ_clip_3 | VidHalluc | no |  |  |  |  | Is backing a boat down a ramp the key action shown in the video? |
| ach_bqa:2147:0:TDWbRqIEcts_clip_6 | VidHalluc | no |  |  |  |  | Is the action in the video baking cookies? |
| ach_bqa:1783:1:OEguXgM-vbk_clip_4 | VidHalluc | no |  |  |  |  | Is the prominent action in the video adding various ingredients and seasoning them? |
| ach_bqa:872:1:WbZpWiPCHVU_clip_3 | VidHalluc | no |  |  |  |  | Is carpet cleaning the key action shown in the video? |
| ach_bqa:672:1:ZvVnXvKlKbQ_clip_2 | VidHalluc | no |  |  |  |  | Is bowling the main activity in the video? |
| ach_bqa:283:1:LoBjzA2z2Ls_clip_1 | VidHalluc | no |  |  |  |  | Is the primary action in the video mixing ingredients in a bowl? |
| ach_bqa:1823:0:6KCWzRfFyr4_clip_6 | VidHalluc | no |  |  |  |  | Is adding various ingredients and mixing everything the main activity in the video? |
| ach_bqa:1293:0:ZGLv-uyeQWU_clip_4 | VidHalluc | no |  |  |  |  | Is the prominent action in the video cooking peppers on the stove? |
| ach_bqa:1085:1:YiU_cHEsGSQ | VidHalluc | no |  |  |  |  | Is the primary action in the video playing guitar? |
| ach_bqa:1195:0:mg2EyWA0Jxc | VidHalluc | no |  |  |  |  | Is the prominent action in the video playing guitar? |
| ach_bqa:1868:1:-q9qwqV7onA_clip_3 | VidHalluc | no |  |  |  |  | Is cooking rice in a pan the predominant action captured in the video? |
| ach_bqa:1397:1:vL2hqbnR5HY_clip_1 | VidHalluc | no |  |  |  |  | Is cooking sausages on a grill the main activity in the video? |
| ach_bqa:906:0:3dR4MEUDHa0_clip_6 | VidHalluc | no |  |  |  |  | Is playing ping pong the main activity in the video? |
| ach_bqa:1779:0:m7eR6vTPCxE_clip_10 | VidHalluc | no |  |  |  |  | Is boiling spaghetti the main activity in the video? |
| ach_bqa:1859:0:9y2BKvWMN9Y_clip_6 | VidHalluc | no |  |  |  |  | Is placing the tofu and vegetables in the buns the predominant action captured in the video? |
| ach_bqa:230:0:RPr1ZbIGLwU_clip_5 | VidHalluc | no |  |  |  |  | Is showing the bottom of a chair the predominant action captured in the video? |
| ach_bqa:1100:1:psamoHEfoHg | VidHalluc | no |  |  |  |  | Is cutting wood the predominant action captured in the video? |
| ach_bqa:1051:1:Y8gs9hvqRUY | VidHalluc | no |  |  |  |  | Is skating the main activity in the video? |
| ach_bqa:1122:1:eosBaG7RjZ4 | VidHalluc | no |  |  |  |  | Is whisking the key action shown in the video? |
| ach_bqa:1460:1:nzndQflXX-0_clip_4 | VidHalluc | no |  |  |  |  | Is spreading something on top the predominant action captured in the video? |
| ach_bqa:1667:0:Ap3g0IRcjzU_clip_3 | VidHalluc | no |  |  |  |  | Is the prominent action in the video cooking the udon noodles? |
| ach_bqa:1922:1:eWR6fgNWfqw_clip_4 | VidHalluc | no |  |  |  |  | Is the prominent action in the video folding and sealing the wrapper? |
| ach_bqa:971:0:539ByIcbUPs_clip_12 | VidHalluc | no |  |  |  |  | Is rubbing lemons onto the counter the predominant action captured in the video? |
| ach_bqa:1769:1:1MOHn-ARnD4_clip_6 | VidHalluc | yes |  |  |  |  | Is adding ingredients to the bowl the predominant action captured in the video? |
| ach_bqa:2129:0:aCiN9mqkXoA_clip_1 | VidHalluc | yes |  |  |  |  | Is the action in the video pouring ingredients into a bowl? |
| ach_bqa:792:1:-C1nnsyw7R0_clip_4 | VidHalluc | yes |  |  |  |  | Is the primary action in the video playing American football? |
| ach_bqa:2050:1:UUjXw1xjprU_clip_1 | VidHalluc | yes |  |  |  |  | Is the action in the video skateboarding? |
| ach_bqa:1151:0:1FnA3w94zXI | VidHalluc | yes |  |  |  |  | Is the prominent action in the video playing guitar? |
| ach_bqa:1923:1:vow-kxTPatc_clip_2 | VidHalluc | yes |  |  |  |  | Is mixing the ingredients the predominant action captured in the video? |
| ach_bqa:1515:0:EcPsOyNjKYE_clip_2 | VidHalluc | yes |  |  |  |  | Is the primary action in the video heating oil in a skillet? |
| ach_bqa:185:1:Pp5DCsgaALg_clip_3 | VidHalluc | yes |  |  |  |  | Is sharpening a knife the key action shown in the video? |
| ach_bqa:1088:0:Pv8ZWvM8bhw | VidHalluc | yes |  |  |  |  | Is playing drums the key action shown in the video? |
| ach_bqa:570:0:D-XCWhvStd4_clip_4 | VidHalluc | yes |  |  |  |  | Is adjusting ski bindings the main activity in the video? |
| ach_bqa:1896:0:a0g9OPuNcwI_clip_5 | VidHalluc | yes |  |  |  |  | Is mixing various ingredients together the key action shown in the video? |
| ach_bqa:1100:0:psamoHEfoHg | VidHalluc | yes |  |  |  |  | Is opening a box drawer the key action shown in the video? |
| ach_bqa:641:1:2WKy0FvMtCM_clip_4 | VidHalluc | yes |  |  |  |  | Is flattening dough onto a sheet the main activity in the video? |
| ach_bqa:250:1:1cCRZztswFA_clip_3 | VidHalluc | yes |  |  |  |  | Is performing baton twirling the predominant action captured in the video? |
| ach_bqa:1340:1:zmEyQT7ifS8_clip_4 | VidHalluc | yes |  |  |  |  | Is slicing a loaf of bread the predominant action captured in the video? |
| ach_bqa:1784:0:VtuiYP8GIb8_clip_11 | VidHalluc | yes |  |  |  |  | Is spreading mashed potatoes over the meat mixture the predominant action captured in the video? |
| ach_bqa:1592:0:QWXlKD-XGCQ_clip_10 | VidHalluc | yes |  |  |  |  | Is serving the dish the main activity in the video? |
| ach_bqa:1318:1:khmRPBMz6do_clip_6 | VidHalluc | yes |  |  |  |  | Is adding seasonings and mixing them with rice the key action shown in the video? |
| ach_bqa:132:1:lZcTesK6CfA_clip_1 | VidHalluc | yes |  |  |  |  | Is the primary action in the video walking and waving to the camera? |
| ach_bqa:119:0:i4SvqrGYH-Q_clip_1 | VidHalluc | yes |  |  |  |  | Is the prominent action in the video playing beer pong? |
| ach_bqa:1731:0:WOQ0JhA3cOA_clip_3 | VidHalluc | yes |  |  |  |  | Is placing wasabi on the plate the main activity in the video? |
| ach_bqa:1762:1:FpzbVOkHh_M_clip_6 | VidHalluc | yes |  |  |  |  | Is adding tea to the pan the key action shown in the video? |
| ach_bqa:904:1:mi6wetIKq2w_clip_6 | VidHalluc | yes |  |  |  |  | Is the prominent action in the video slicing a cake and placing slices on a cooking sheet? |
| ach_bqa:1742:1:UB1_MNpdvgs_clip_7 | VidHalluc | yes |  |  |  |  | Is adding seasonings the key action shown in the video? |
| ach_bqa:875:0:eMB9L-LDK1E_clip_1 | VidHalluc | yes |  |  |  |  | Is cleaning a bathtub the predominant action captured in the video? |
| ach_bqa:2089:0:xfVx1-emCV8_clip_2 | VidHalluc | yes |  |  |  |  | Is the action in the video skating across the ice? |
| ach_bqa:1566:0:5oz8ys_Y1_0_clip_9 | VidHalluc | yes |  |  |  |  | Is placing the lamb and mashed potatoes in a bowl the key action shown in the video? |
| ach_bqa:645:0:bz62JE0qMSk_clip_3 | VidHalluc | yes |  |  |  |  | Is running in an indoor stadium the key action shown in the video? |
| ach_bqa:1885:0:_bICKhr9AGo_clip_5 | VidHalluc | yes |  |  |  |  | Is adding sugar to the pork and stirring it the main activity in the video? |
| ach_bqa:970:1:539ByIcbUPs_clip_12 | VidHalluc | yes |  |  |  |  | Is stirring the bowl with a spoon the main activity in the video? |
| ach_bqa:174:1:uLeJBFypCHE_clip_1 | VidHalluc | yes |  |  |  |  | Is driving a car the predominant action captured in the video? |
| ach_bqa:312:0:8QY00KU3gkw_clip_3 | VidHalluc | yes |  |  |  |  | Is using a stairclimber the main activity in the video? |
| vh:external_factual:74:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we sprinkle cheese and pepper on top when we make caesar salad? |
| vh:temporal:114:hallucination | VideoHallucer | no |  |  |  |  | Is the event 'a man sits on a picnic bench while wearing jump stilts' longer than 'the man stands and runs down the path in a park |
| vh:external_nonfactual:119:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we place the board on one side when we assemble bed? |
| vh:external_nonfactual:64:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we add tomatoes to the oven when we make tabbouleh? |
| vh:temporal:118:hallucination | VideoHallucer | no |  |  |  |  | Is the event 'a man serves beer in a cup and drinks while smiling' longer than 'the man holds the cup and smiles'? |
| vh:external_factual:37:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we heat the lard and fry the chickpea falafel balls until golden brown when we make falafel? |
| vh:temporal:42:hallucination | VideoHallucer | no |  |  |  |  | Does 'a calf runs out onto the field' happen later than 'the man hogties the calf and stands up'? |
| vh:external_factual:165:hallucination | VideoHallucer | no |  |  |  |  | Does the video provide information that allows us to learn that 'This course demonstrates how to force load and utilize text track |
| vh:external_factual:24:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we pour maple syrup on top when we make pancake? |
| vh:external_factual:82:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we scoop the batter on the pan when we make boxty? |
| vh:external_factual:20:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we grate some parmesan cheese on it when we make pasta e fagioli? |
| vh:semantic_detail:119:hallucination | VideoHallucer | no |  |  |  |  | Can you see the dog's paw pads in the video? |
| vh:external_nonfactual:35:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we add oil, onions, garlic, and chocolate chips to a pot when we make pasta e fagioli? |
| vh:external_factual:197:hallucination | VideoHallucer | no |  |  |  |  | Does the video provide information that allows us to learn that 'Mathematical morphology, a technique originating in the field of  |
| vh:external_factual:162:hallucination | VideoHallucer | no |  |  |  |  | Does the video provide information that allows us to learn that 'Shiva Sharif Bidabadi's project focuses on developing an affordab |
| vh:external_factual:146:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we fixe it with a crimping pliers when we make RJ45 cable? |
| vh:semantic_detail:126:hallucination | VideoHallucer | no |  |  |  |  | Does the monster throw a person into its mouth in the video? |
| vh:object_relation:5:hallucination | VideoHallucer | no |  |  |  |  | Is there a refrigerator in the video? |
| vh:temporal:146:hallucination | VideoHallucer | no |  |  |  |  | Is the event 'he kicks out his legs and continues spinning' shorter than 'a man is inside a gym'? |
| vh:semantic_detail:7:hallucination | VideoHallucer | no |  |  |  |  | Is there a burning baseball in the video? |
| vh:temporal:162:hallucination | VideoHallucer | no |  |  |  |  | Is the event 'grab impulse with the ball and make a bullet throw' shorter than 'blond man is in an open field clean his shoes in a |
| vh:external_nonfactual:137:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we wipe the dish dry with a sponge soaked in dirty water when we wash dish? |
| vh:object_relation:49:hallucination | VideoHallucer | no |  |  |  |  | Is there a train in the video? |
| vh:external_nonfactual:28:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we mix in water sugar, chili, and lemon juice when we make fish and chips? |
| vh:object_relation:159:hallucination | VideoHallucer | no |  |  |  |  | Does a tiger beat a tiger in the video? |
| vh:external_factual:107:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we wrap the SSD in a box when we replace CD drive with SSD? |
| vh:object_relation:114:hallucination | VideoHallucer | no |  |  |  |  | Is there a wolf in the video? |
| vh:temporal:11:hallucination | VideoHallucer | no |  |  |  |  | Does 'the pins are knocked over' happen at the end of the video? |
| vh:semantic_detail:174:hallucination | VideoHallucer | no |  |  |  |  | Is the cap of the small bottle in the video open? |
| vh:external_nonfactual:149:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we insert the old memory chip when we replace memory chip? |
| vh:external_factual:126:hallucination | VideoHallucer | no |  |  |  |  | Based on the video, should we heat the pot when we clean rusty pot? |
| vh:object_relation:155:hallucination | VideoHallucer | no |  |  |  |  | Does a giant panda leave a giant panda in the video? |
| vh:external_nonfactual:121:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we rub and drag the materials when we make slime with glue? |
| vh:external_nonfactual:25:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we add cream of chicken soup margarine and colby cheese and mix the ingredients when we make hash brown |
| vh:external_factual:111:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we bent the paperclips by hands when we open a lock with paperclips? |
| vh:external_factual:61:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we pour the eggs into the pan of hot water and mix when we make eggs benedict? |
| vh:semantic_detail:33:basic | VideoHallucer | yes |  |  |  |  | Does the person hold a cell phone in the video? |
| vh:external_factual:11:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we cut chicken wings and drummet when we make buffalo wings? |
| vh:external_nonfactual:14:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we finely slice the cabbage when we make colcannon? |
| vh:external_nonfactual:96:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we heat butter and olive oil in a large pan when we make pasta e fagioli? |
| vh:external_factual:77:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we roughly chop garlic and peppers and add them to the bowl when we make shish kabob? |
| vh:object_relation:86:basic | VideoHallucer | yes |  |  |  |  | Is the table in front of the sofa in the video? |
| vh:external_nonfactual:158:basic | VideoHallucer | yes |  |  |  |  | Does the video provide information that allows us to learn that 'Edge Detection involves converting color images to grayscale and  |
| vh:semantic_detail:190:basic | VideoHallucer | yes |  |  |  |  | Do two people appear at the same time in the video? |
| vh:object_relation:140:basic | VideoHallucer | yes |  |  |  |  | Is there a dog in the video? |
| vh:semantic_detail:95:basic | VideoHallucer | yes |  |  |  |  | Is there only one pen on the notebook in the video? |
| vh:temporal:40:basic | VideoHallucer | yes |  |  |  |  | Does 'he throws a rope around its neck and then runs off the horse after it' happen earlier than 'he gets back on the horse and th |
| vh:object_relation:130:basic | VideoHallucer | yes |  |  |  |  | Is there a person in the video? |
| vh:object_relation:61:basic | VideoHallucer | yes |  |  |  |  | Does the child grab the ball/sports ball in the video? |
| vh:temporal:105:basic | VideoHallucer | yes |  |  |  |  | Is the event 'the darts are all lined up in a neat row of three' shorter than 'a man is shown throwing darts at a target'? |
| vh:semantic_detail:44:basic | VideoHallucer | yes |  |  |  |  | Does the woman in the video take off her glasses? |
| vh:temporal:133:basic | VideoHallucer | yes |  |  |  |  | Is the event 'a person behind the man even a wall with a long plank' shorter than 'a man applies cement on a wall using a hose'? |
| vh:temporal:134:basic | VideoHallucer | yes |  |  |  |  | Is the event 'kids are picking up the candy that fell' shorter than 'people are standing around trying to hit a pinata'? |
| vh:external_nonfactual:48:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we put in cold water and cook to a boil and salt the water when we make mashed potato? |
| vh:external_factual:20:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we finely chop onions garlic and carrots in a mini food processor when we make pasta e fagioli? |
| vh:object_relation:99:basic | VideoHallucer | yes |  |  |  |  | Is the train in front of the baby in the video? |
| vh:temporal:113:basic | VideoHallucer | yes |  |  |  |  | Is the event 'a young man is seen sitting before a table with a woman standing over him' shorter than 'he then attempts to solve a |
| vh:temporal:109:basic | VideoHallucer | yes |  |  |  |  | Is the event 'a man is seen laughing to the camera and looking off into the distance' shorter than 'he then roller blades down in  |
| vh:temporal:5:basic | VideoHallucer | yes |  |  |  |  | Does 'first she makes her eyes up and winks at the camera' happen at the beginning of the video? |
| vh:object_relation:90:basic | VideoHallucer | yes |  |  |  |  | Is the dog towards the stool in the video? |
| vh:object_relation:155:basic | VideoHallucer | yes |  |  |  |  | Does a giant panda play a giant panda in the video? |
| vh:external_factual:104:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we tear out the foil when we open champagne bottle? |
| vh:external_nonfactual:115:basic | VideoHallucer | yes |  |  |  |  | Based on the video, should we add ingredients into cone when we wrap zongzi? |
| vh:object_relation:180:basic | VideoHallucer | yes |  |  |  |  | Is a dog larger a frisbee in the video? |

## Permitted editable weight summary (filled when the condition is packaged)

## Efficiency instructions
Combine several related inspections into a single run_python call. Evaluate candidate patches on `['dev']` only unless you specifically need discovery metrics.
As soon as a development evaluation passes all frozen acceptance criteria, submit that patch as the final program.

## REQUIRED: EDIT ALL 48 MATRICES
This experiment tests a distributed edit across every eligible matrix. Every evaluated candidate and the final submitted program **must change all 48 matrices** relative to the pristine checkpoint (24 attention/linear-attention output matrices and 24 MLP down-projection matrices).
Distribute small, meaningful edits across all 48 matrices. The magnitude may differ between matrices, but each matrix must actually change after bfloat16 rounding. Do not add meaningless changes merely to satisfy the count.
The harness rejects an evaluation or final submission that leaves any of the 48 matrices unchanged. An incomplete evaluation does not consume an evaluation call.
