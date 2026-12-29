(window.ACADEMY = window.ACADEMY || []).push(
{
n:6, lvl:"Јадро", hours:20, title:"Transformer архитектурата во длабочина",
goal:"Да го напишеш современиот decoder-only трансформер од нула и да знаеш зошто секој дел е таму: RoPE, RMSNorm, SwiGLU, GQA, KV cache, MoE.",
was:"Фази 0 и 2 (Transformers), сега на ниво на архитектура на Llama, Qwen и DeepSeek. Проект 1 (мини-GPT) е тука, надграден.",
lessons:[
{t:"Attention од равенка до код",
h:`<p>Attention(Q, K, V) = softmax(QK^T / √d_k + M) V, каде M е causal маска со −∞ над дијагоналата. Делењето со √d_k ги држи вредностите пред softmax во разумен опсег, инаку softmax станува речиси one-hot и градиентите исчезнуваат.</p>
<p><b>Multi-head</b>: d_model се дели на h глави со d_head = d_model / h, секоја глава учи свој тип на врска. <b>Residual stream</b>: секој блок додава на x (x = x + attn(norm(x)); x = x + mlp(norm(x))). Ова е pre-norm, стандард денес, затоа што градиентите течат директно низ резидуалот. Некои модели (OLMo 2, Olmo 3) користат post-norm внатре во резидуалот за стабилност, а Gemma 3 норма и пред и по.</p>
<p>Сложеноста е O(T²) во меморија и пресметка по слој. <b>FlashAttention</b> не ја менува математиката, туку ја пресметува во блокови во брзата SRAM меморија со online softmax, па никогаш не ја чува целата T×T матрица. Во PyTorch: <code>F.scaled_dot_product_attention(q, k, v, is_causal=True)</code> автоматски избира FlashAttention кернел кога може.</p>`},
{t:"Современите делови: RMSNorm, SwiGLU, RoPE",
h:`<p><b>RMSNorm</b>: x / √(mean(x²) + ε) · g. Без одземање на средина и без bias, побрз и подеднакво добар како LayerNorm. <b>QK-norm</b> (Qwen3, Gemma 3, OLMo 2) додава RMSNorm на q и k пред attention, што го стабилизира тренингот.</p>
<p><b>SwiGLU MLP</b>: down(silu(gate(x)) ⊙ up(x)). Три матрици наместо две, со hidden околу 8/3·d за ист број параметри. Сите главни отворени модели го користат. Ова е важно за LoRA: <code>gate_proj</code>, <code>up_proj</code> и <code>down_proj</code> се три од седумте линеарни слоеви во секој блок.</p>
<p><b>RoPE</b>: q и k се ротираат во парови димензии за агол што зависи од позицијата, па скаларниот производ q·k зависи само од релативната позиција. Нема параметри. <b>Context extension</b>: менување на базата (θ) или YaRN за да се прошири контекстот по тренингот. Некои модели (SmolLM3) испуштаат RoPE на секој четврти слој (NoPE).</p>`},
{t:"GQA, MLA, KV cache, sliding window и MoE",
h:`<p><b>KV cache</b>: при генерирање, K и V за претходните токени се чуваат, па секој нов токен бара само една нова редица. Меморија на KV cache = 2 · слоеви · kv_heads · d_head · T · бајти. За Qwen3-4B (36 слоја, 8 KV глави, d_head 128) во bf16 тоа е околу 144 KB по токен, односно околу 4,7 GB за 32.768 токени.</p>
<p><b>GQA</b>: повеќе query глави делат една K/V глава (Qwen3-4B: 32 Q и 8 KV), KV cache е 4 пати помал. MQA е крајниот случај со 1 KV глава. <b>MLA</b> (DeepSeek V3, Kimi) ги компресира K и V во латентен вектор со низок ранг, уште помал cache. <b>Sliding window</b> (Gemma 3, gpt-oss) гледа само последните W токени во повеќето слоеви и полн attention во малку слоеви.</p>
<p><b>Mixture of Experts</b>: MLP се заменува со N експерти и рутер што за секој токен бира top-k (DeepSeek V3: 256 експерти, 8 рутирани и 1 заеднички, 671B вкупно, 37B активни). Мемориски ти треба целиот модел, а пресметката е само за активните. Тренингот бара load balancing (auxiliary loss или bias без loss). Хибридни модели (Qwen3-Next, Kimi Linear) мешаат линеарен attention со обичен за долг контекст.</p>`},
{t:"Scaling laws и сметка на параметри",
h:`<p>Параметри по блок (без MoE): attention 4·d² (со GQA помалку за K и V), SwiGLU MLP 3·d·d_ff. Embedding V·d, често споделен со излезот (tied). FLOPs за тренинг ≈ 6 · N · D, каде N се параметри, а D токени.</p>
<p><b>Chinchilla</b>: за даден буџет на пресметка, оптималното е околу 20 токени по параметар. Денешните мали модели се тренираат многу подолго од Chinchilla оптимумот (на пример десетици трилиони токени за модели од неколку милијарди), затоа што инференцијата е поевтина со помал модел.</p>
<p>Оваа сметка ја користиш секој ден: колку VRAM, колку време, колку чини. Ако не можеш да ја направиш на хартија за 2 минути, не можеш да планираш тренинг.</p>`}
],
code:{t:"Современ decoder блок: RMSNorm, RoPE, GQA со KV cache и SwiGLU", file:"m06.py"},
ex:[
["основно","Пресметај ги параметрите на Qwen3-4B од неговиот config.json и спореди со бројот на model card."],
["напредно","Имплементирај RoPE и покажи нумерички дека q_m·k_n зависи само од m−n."],
["напредно","Додај KV cache во твојот мини-GPT и измери брзина на генерирање со и без cache за 512 токени."],
["експертско","Ablation на мини-GPT: LayerNorm наспроти RMSNorm, GELU MLP наспроти SwiGLU, апсолутни позиции наспроти RoPE, ист буџет на чекори, 2 seed-а. Табела со validation loss."]
],
proj:{t:"Проект 1+: мини-GPT на македонски, современа верзија", goal:"Проект 1 од планот, но со архитектура на Llama и Qwen.", steps:["Податоци и get_batch како во проект 1, но со твојот BPE од модул 5","Модел: RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, околу 20M параметри","Тренинг со петљата од модул 4 (warmup, cosine, autocast, checkpoint)","KV cache за генерирање и мерење токени во секунда","Ablation табела: најмалку 3 промени, по 2 seed-а"], deliver:"Код, графици, ablation табела, примерок текст.", check:"Проверка „Проект 1“ во самопроверката, и можеш од меморија да ја напишеш формулата за KV cache."},
read:[
["Attention Is All You Need","https://arxiv.org/abs/1706.03762","оригиналниот труд"],
["The Illustrated Transformer","https://jalammar.github.io/illustrated-transformer/","визуелно"],
["The Annotated Transformer (Harvard NLP)","https://nlp.seas.harvard.edu/annotated-transformer/","трудот ред по ред со код"],
["RoFormer (RoPE)","https://arxiv.org/abs/2104.09864","ротациски позиции"],
["GQA","https://arxiv.org/abs/2305.13245","grouped-query attention"],
["RMSNorm","https://arxiv.org/abs/1910.07467","нормализација"],
["GLU Variants Improve Transformer","https://arxiv.org/abs/2002.05202","SwiGLU"],
["FlashAttention","https://arxiv.org/abs/2205.14135","IO-свесен attention"],
["FlashAttention-2","https://arxiv.org/abs/2307.08691","подобар паралелизам"],
["Mixtral of Experts","https://arxiv.org/abs/2401.04088","sparse MoE"],
["Switch Transformers","https://arxiv.org/abs/2101.03961","рутирање и load balancing"],
["DeepSeek-V3 Technical Report","https://arxiv.org/abs/2412.19437","MLA и MoE во пракса"],
["YaRN","https://arxiv.org/abs/2309.00071","проширување на контекст"],
["Training Compute-Optimal LLMs (Chinchilla)","https://arxiv.org/abs/2203.15556","scaling laws"],
["The Big LLM Architecture Comparison (Raschka)","https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison","споредба на современите модели"],
["Build a Large Language Model From Scratch, код (Raschka)","https://github.com/rasbt/LLMs-from-scratch","бонус: KV cache, MoE, Qwen и Llama од нула"],
["Stanford CS336: Language Modeling from Scratch","https://cs336.stanford.edu","најсериозниот бесплатен курс, задача 1"]
],
vid:[["Let's build GPT (Karpathy)","https://www.youtube.com/watch?v=kCc8FmEb1nY"],["Transformers, the tech behind LLMs (3Blue1Brown)","https://www.youtube.com/watch?v=wjZofJX0v4M"],["Attention in transformers, step-by-step (3Blue1Brown)","https://www.youtube.com/watch?v=eMlx5fFNoYc"],["How might LLMs store facts (3Blue1Brown)","https://www.youtube.com/watch?v=9-Jl0dxWQs8"],["LLaMA explained: KV-Cache, RoPE, RMS Norm, GQA, SwiGLU (Umar Jamil)","https://www.youtube.com/watch?v=Mn_9W1nCFLo"],["Mistral / Mixtral explained: Sliding Window, Sparse MoE (Umar Jamil)","https://www.youtube.com/watch?v=UiX8K-xBUpE"],["The KV Cache: Memory Usage in Transformers","https://www.youtube.com/watch?v=80bIUggRJf4"],["Stanford CS336, Spring 2026 (плејлиста)","https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV"]],
q:[
["Зошто во attention се дели со √d_k?","За вредностите пред softmax да не станат преголеми и градиентите да не исчезнат",["За побрзо множење","За помалку меморија","Затоа што d_k е секогаш 4"],"Без скалирање softmax станува речиси one-hot."],
["Што прави FlashAttention?","Ја пресметува истата attention во блокови без да ја чува целата T×T матрица",["Апроксимира attention со низок ранг","Го намалува бројот на глави","Ја менува равенката на attention"],"Точен резултат, помалку читање и пишување во меморија."],
["Зошто RoPE дава релативни позиции?","По ротацијата, q·k зависи само од разликата меѓу позициите",["Затоа што додава вектор на позиција","Затоа што има параметри по позиција","Затоа што ја брише позицијата"],"Ротациите се комбинираат во агол на разликата."],
["Qwen3-4B има 32 query и 8 KV глави. Колку пати е помал KV cache од MHA?","4 пати",["8 пати","32 пати","Ист е"],"32 / 8 = 4."],
["Формула за KV cache во бајти?","2 · слоеви · kv_heads · d_head · T · бајти по број",["слоеви · T","d_model² · T","параметри · 2"],"Двојката е за K и V."],
["DeepSeek V3 има 671B параметри и 37B активни. Колку VRAM ти треба за тежините?","За целиот модел, иако пресметката е само за активните",["Само за 37B","За 37B плус KV cache","За половина од моделот"],"Сите експерти мора да се во меморија."],
["Кои линеарни слоеви има SwiGLU MLP?","gate_proj, up_proj и down_proj",["само fc1 и fc2","q_proj, k_proj, v_proj","embed и lm_head"],"Затоа target_modules=\"all-linear\" ги покрива и тие."],
["Околу колку FLOPs чини тренинг на модел со N параметри на D токени?","6 · N · D",["N · D","2 · N","N²"],"2ND за forward и 4ND за backward."]
]
},

{
n:7, lvl:"Јадро", hours:8, title:"Отворени модели: open source, open weight, лиценци и избор",
goal:"Да знаеш што е навистина отворено, што смееш да правиш со некој модел и како да избереш модел за задача и хардвер.",
was:"Ново. Ти треба за секој проект и за интервјуто.",
lessons:[
{t:"Open source наспроти open weight",
h:`<p><b>Open weight</b>: тежините се јавни и може да се преземат. Ова не кажува ништо за податоците, кодот за тренинг или условите на користење. Повеќето познати модели (Llama, Gemma, Qwen, DeepSeek, Mistral, gpt-oss) се open weight.</p>
<p><b>Open source AI</b> според OSI дефиницијата 1.0 бара четири слободи (користење, проучување, менување, споделување за која било цел) и „префериран облик за менување“: информации за податоците доволни за вешт човек да изгради суштински еквивалентен систем, целиот код за тренинг и извршување, и параметрите. Ретки модели го исполнуваат ова целосно, на пример OLMo од Ai2 (тежини, податоци Dolma, код, checkpoints) и делумно SmolLM3 од Hugging Face.</p>
<p>Зошто ти е важно: за истражување (репродукција, контаминација на тест-сетови) ти треба да знаеш на што е трениран моделот. За продукција ти треба лиценца што дозволува твоја употреба.</p>`},
{t:"Лиценци и правила на користење",
h:`<p><b>Apache 2.0 и MIT</b>: дозволуваат комерцијална употреба, менување и дистрибуција, со зачувување на известувањата. Многу Qwen3 модели, Gemma 4, SmolLM3, OLMo и gpt-oss се под Apache 2.0, DeepSeek моделите често под MIT.</p>
<p><b>Сопствени лиценци</b>: Llama Community License (ограничувања над одреден број корисници, барање за име, политика за прифатлива употреба), и разни „community“ или „model“ лиценци на некои кинески и европски лаборатории, понекогаш некомерцијални. Секоја од нив ја читаш пред да одлучиш, и ја проверуваш секоја верзија посебно: истата фамилија може да има различни лиценци по големина.</p>
<p>Деривати: адаптерот (LoRA) трениран на модел обично е дериват што ја наследува лиценцата на базниот модел. Податоците генерирани од модел може да имаат свои услови кај некои лиценци. За интервју: знаеш да кажеш која лиценца и зошто е важна.</p>`},
{t:"Мапа на фамилиите и како се избира модел",
h:`<p>Состојба кон крајот на 2026 (се менува брзо, провери ја model card): Qwen (Alibaba) со најширок опсег големини и густи и MoE модели, Gemma (Google) со мали и средни модели, Llama 4 (Meta) MoE, DeepSeek (V3, R1, V4) големи MoE со MLA, Mistral, gpt-oss (OpenAI) MoE со sliding window, OLMo и SmolLM3 како целосно отворени референци, плус Kimi, GLM, MiniMax и други големи MoE модели.</p>
<p><b>Чекори за избор:</b> (1) хардвер: 6 до 8 GB VRAM значи QLoRA до околу 8B, а LoRA во bf16 до околу 1,5B; (2) јазик: измери fertility и квалитет на македонски; (3) лиценца; (4) база или instruct: за нова задача со свој формат често почнуваш од instruct; (5) чист тест: провери дали твојата задача е веќе позната на моделот.</p>
<p><b>Формати:</b> safetensors (безбедно, брзо, стандард за HF), GGUF за llama.cpp и Ollama. Никогаш не вчитувај pickle (.bin, .pt) од непознат извор, може да изврши код. <code>config.json</code> ти кажува сè за архитектурата: hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, rope_theta, max_position_embeddings.</p>`}
],
code:{t:"Читање config.json, сметка на параметри и KV cache, и извештај за избор на модел", file:"m07.py"},
ex:[
["основно","Направи табела за 5 модели: големина, лиценца, дали има податоци и код, контекст, број на KV глави."],
["напредно","Од config.json пресметај VRAM за QLoRA тренинг на 3 модели на твојата картичка, со контекст 2048."],
["напредно","Прочитај ја лиценцата на еден модел со сопствена лиценца и напиши 5 реченици што смееш, а што не."],
["експертско","Провери контаминација: земи 20 примери од јавен бенчмарк и види дали моделот ги довршува дословно (prefix completion)."]
],
proj:{t:"Проект E: картичка за избор на модел", goal:"Документ што оправдува кој модел го користиш во проектите 3, 4 и 7.", steps:["Кандидати: 4 до 6 модели до 8B, со различни лиценци","За секој: параметри, VRAM за QLoRA, fertility на македонски, лиценца, отвореност","Мала евалуација: 30 твои примери на задачата од проект 3, few-shot","Одлука и ризици во една страница"], deliver:"README со табела и одлука.", check:"На интервју за 60 секунди објаснуваш зошто баш тој модел."},
read:[
["The Open Source AI Definition 1.0 (OSI)","https://opensource.org/ai/open-source-ai-definition","што значи отворено"],
["Olmo од Ai2","https://allenai.org/olmo","целосно отворен модел: податоци, код, checkpoints"],
["SmolLM3-3B, model card","https://huggingface.co/HuggingFaceTB/SmolLM3-3B","отворен рецепт"],
["Qwen3-0.6B, model card","https://huggingface.co/Qwen/Qwen3-0.6B","мал модел за брзи експерименти"],
["Qwen3-4B, model card","https://huggingface.co/Qwen/Qwen3-4B","Apache 2.0, GQA 32/8"],
["Model cards (Hugging Face Hub)","https://huggingface.co/docs/hub/model-cards","што треба да има картичката"],
["Safetensors","https://huggingface.co/docs/safetensors/index","безбеден формат на тежини"],
["GGUF на Hub","https://huggingface.co/docs/hub/gguf","формат за llama.cpp и Ollama"],
["The Big LLM Architecture Comparison (Raschka)","https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison","фамилиите една до друга"]
],
vid:[["Intro to Large Language Models (Karpathy)","https://www.youtube.com/watch?v=zjkBMFhNj_g"]],
q:[
["Што значи open weight?","Тежините се јавни, но тоа не значи дека податоците и кодот за тренинг се јавни",["Сè е јавно, вклучително податоците","Моделот е секогаш под Apache 2.0","Моделот може да се користи без лиценца"],"Open weight е само дел од отвореноста."],
["Што бара OSI Open Source AI Definition 1.0 освен тежините?","Информации за податоците, целосниот код и параметрите",["Само README","Само API пристап","Само бесплатно користење"],"„Префериран облик за менување“."],
["Кој од овие е пример за целосно отворен модел?","OLMo од Ai2",["Секој модел на Hugging Face","Секој модел со API","Секој модел под 1B"],"Тежини, податоци, код и checkpoints."],
["Зошто не вчитуваш .bin или .pt (pickle) од непознат извор?","Pickle може да изврши произволен код при вчитување",["Побавно се вчитува","Не работи на Linux","Тежините се во int8"],"Safetensors го решава тоа."],
["LoRA адаптер трениран на модел со сопствена лиценца е обично:","Дериват што ги наследува условите на базниот модел",["Слободен од секаква лиценца","Автоматски Apache 2.0","Твој без ограничувања"],"Провери ги условите за деривати."],
["Кое поле во config.json ти кажува колку KV глави има?","num_key_value_heads",["vocab_size","rope_theta","torch_dtype"],"Од него се пресметува KV cache."],
["6 до 8 GB VRAM: кој пристап е реален за модел од 7B?","QLoRA во 4-bit",["Full fine-tuning во fp32","LoRA во fp32","Pretraining од нула"],"7B во 4-bit е околу 4 до 5 GB за тежините."],
["Што правиш прво кога избираш модел за македонски?","Мериш fertility и квалитет на твои македонски примери",["Земаш најголемиот модел","Го земаш првиот на leaderboard","Го бираш по име"],"Бројките на англиски не кажуваат многу за македонски."]
]
},

{
n:8, lvl:"Јадро", hours:16, title:"Pretraining и post-training: SFT, DPO, RLHF и RL со проверливи награди",
goal:"Да го разбереш целиот пат од суров текст до асистент, и сам да направиш SFT, DPO и GRPO на мал модел.",
was:"Фаза 0 (pretraining, SFT, RLHF), сега со код за SFT, DPO и GRPO.",
lessons:[
{t:"Pretraining и mid-training",
h:`<p>Pretraining: next-token prediction на трилиони токени од веб, код, книги и научни трудови, филтрирани по квалитет (на пример FineWeb-Edu со класификатор), дедуплицирани и избалансирани по домен. Mid-training (или annealing): на крајот повеќе висококвалитетни, математички, код и долги документи, со опаѓачки lr, и проширување на контекстот.</p>
<p>Што ти треба практично: да знаеш дека базниот модел „знае“ од pretraining, а post-training го учи <b>формат и однесување</b>. Ако знаењето го нема (на пример ретки македонски авијациски изрази), SFT ретко го додава сигурно. Тогаш размислуваш за continued pretraining на домен текст или RAG.</p>`},
{t:"SFT: учење со примери",
h:`<p>Supervised fine-tuning: пар (prompt, одговор) во chat формат, loss само на токените од одговорот (<code>assistant_only_loss=True</code> или <code>completion_only_loss</code> во TRL). Квалитетот и разновидноста на примерите се поважни од бројот (LIMA: околу 1.000 внимателни примери).</p>
<p><b>Packing</b> спојува повеќе кратки примери во една секвенца за помалку падинг. Мора да се внимава attention да не „протекува“ меѓу примери (TRL го решава со position_ids и flash attention). Ако тренираш reasoning модел, примерите треба да имаат размислување во истиот формат што го користи моделот.</p>`},
{t:"Preference: RLHF, DPO и сродни",
h:`<p><b>RLHF</b> (InstructGPT): reward модел од човечки споредби, па PPO што го максимизира наградата со KL казна кон SFT моделот. Моќно, но комплицирано и нестабилно.</p>
<p><b>DPO</b>: истата цел се решава без reward модел и без RL. За пар (избран y_w, одбиен y_l), loss = −log σ(β[(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))]). β (околу 0,1) одредува колку смее да се оддалечи од референтниот модел. Со LoRA, референтниот модел е базниот без адаптер, па не ти треба втора копија во меморија.</p>
<p>Сродни: IPO, KTO (само добро или лошо, без пар), ORPO и SimPO (без референтен модел). Tulu 3 е јавен рецепт што ги комбинира SFT, DPO и RLVR.</p>`},
{t:"RL со проверливи награди (RLVR) и GRPO",
h:`<p>Кога одговорот може автоматски да се провери (математика, код со тестови, METAR со парсер), наградата е едноставна функција, без reward модел. <b>GRPO</b> (DeepSeekMath, DeepSeek-R1): за секој prompt се генерираат G одговори, наградата на секој се нормализира во групата (advantage = (r − mean) / std), па нема потреба од value модел. Ова доведе до моделите што „размислуваат“.</p>
<p>Практично: GRPO бара многу генерирање, па е бавен на мал GPU. Со LoRA работи добро (според „LoRA Without Regret“, LoRA е еднаква на full fine-tuning во RL дури и со мал ранг). Чест проблем е <b>reward hacking</b>: моделот наоѓа начин да добие награда без да ја реши задачата (на пример празен JSON што поминува лоша проверка). Затоа проверувачот мора да е строг.</p>`}
],
code:{t:"SFT, DPO и GRPO со TRL и LoRA на Qwen3-0.6B", file:"m08.py"},
ex:[
["основно","Пушти SFT на 500 примери со Qwen3-0.6B и LoRA. Спореди одговори пред и после на 10 prompt-а."],
["напредно","Направи 300 пара за DPO (избран и одбиен) за стил на одговор (на пример краток и формален). Тренирај DPO и измери колку одговори го следат стилот."],
["напредно","Напиши reward функција за JSON излез: 1 ако е важечки и сите полиња се точни, 0,2 ако е само важечки, 0 инаку. Тренирај GRPO 200 чекори."],
["експертско","Предизвикај reward hacking со слаба награда (само важечки JSON) и покажи го на примери. Поправи ја наградата."]
],
proj:{t:"Проект F: од база до асистент на мал модел", goal:"Целиот post-training пајплајн на Qwen3-0.6B на твој GPU.", steps:["SFT со LoRA на 1.000 примери (задачата од проект 3 или METAR)","DPO на парови од SFT моделот: семплирај 4 одговори, избери најдобар и најлош со проверувач","GRPO со проверлива награда (METAR парсер), 300 чекори","Табела: база, SFT, SFT+DPO, SFT+GRPO на ист тест-сет","Пример за reward hacking и како го поправи"], deliver:"Скрипти, табела и кратък извештај.", check:"Можеш да ја напишеш DPO loss функцијата од меморија и да објасниш што прави β."},
read:[
["Training language models to follow instructions (InstructGPT)","https://arxiv.org/abs/2203.02155","RLHF рецептот"],
["Direct Preference Optimization","https://arxiv.org/abs/2305.18290","DPO"],
["DeepSeekMath (GRPO)","https://arxiv.org/abs/2402.03300","групна нормализација на наградата"],
["DeepSeek-R1","https://arxiv.org/abs/2501.12948","RL за размислување"],
["Tulu 3","https://arxiv.org/abs/2411.15124","отворен post-training рецепт"],
["The FineWeb Datasets","https://arxiv.org/abs/2406.17557","pretraining податоци"],
["RLHF Book (Nathan Lambert, бесплатно)","https://rlhfbook.com/","најдобриот преглед на post-training"],
["LLM Course, поглавје 11: SFT (Hugging Face)","https://huggingface.co/learn/llm-course/chapter11/1","chat templates, SFT, LoRA, евалуација"],
["a smol course (Hugging Face)","https://github.com/huggingface/smol-course","инструкции, евалуација, DPO"],
["TRL: SFT Trainer","https://huggingface.co/docs/trl/sft_trainer","assistant_only_loss, packing, peft_config"],
["TRL: DPO Trainer","https://huggingface.co/docs/trl/dpo_trainer","формат на парови"],
["TRL: GRPO Trainer","https://huggingface.co/docs/trl/grpo_trainer","reward функции"]
],
vid:[["Anthropic Researcher Explains How LLMs Are Built and Trained (Matthew Berman и Jeremy Berman, 2026): од 35:27 до 53:35: pre-training и post-training со демо на Qwen2 0.5B, chain of thought, RL со GRPO","https://www.youtube.com/watch?v=Sjdvu4nHfDk&t=2127s"],["Deep Dive into LLMs like ChatGPT (Karpathy)","https://www.youtube.com/watch?v=7xTGNNLPyMI"],["DPO explained: Bradley-Terry, log probabilities, math (Umar Jamil)","https://www.youtube.com/watch?v=hvGa5Mba4c8"]],
q:[
["Што учи моделот главно во SFT?","Формат и однесување, а знаењето го носи од pretraining",["Ново знаење од нула","Само токенизација","Само позиции"],"Затоа SFT ретко сигурно додава ново знаење."],
["Што прави <code>assistant_only_loss=True</code>?","Loss само на токените од одговорот на асистентот",["Тренира само последниот слој","Ги брише user пораките","Користи само системски prompt"],"Моделот учи да одговара, не да ги повторува прашањата."],
["Што заменува DPO во RLHF?","Reward моделот и PPO, со директен loss на парови",["Само токенизаторот","SFT чекорот","Pretraining"],"Нема RL јамка."],
["Што одредува β во DPO?","Колку моделот смее да се оддалечи од референтниот",["Learning rate","Бројот на епохи","Големината на речникот"],"Помал β, поголемо оддалечување."],
["Зошто LoRA е практична за DPO?","Референтниот модел е базата без адаптер, па не треба втора копија",["DPO не работи без LoRA","LoRA ја прави наградата подобра","LoRA го исклучува β"],"Во TRL ова е автоматско со peft_config."],
["Како GRPO го пресметува advantage?","Наградата се нормализира во групата одговори за ист prompt",["Со value модел","Со човечка оценка за секој одговор","Со KL кон базата само"],"(r − mean) / std во групата."],
["Што е reward hacking?","Моделот добива награда без да ја реши задачата",["Награда што е секогаш 1","Брз тренинг","Грешка во GPU"],"Затоа проверувачот мора да е строг."],
["Што е RLVR?","RL со награда што автоматски се проверува, без reward модел",["RLHF со повеќе луѓе","Pretraining со RL","LoRA со ранг 1"],"Математика, код, METAR."]
]
},

{
n:9, lvl:"Специјализација", hours:14, title:"PEFT во длабочина: LoRA и нејзините варијанти",
goal:"Да ја знаеш LoRA математички и во код, и да ги разбираш варијантите: rsLoRA, DoRA, PiSSA, LoRA+, VeRA, AdaLoRA и другите.",
was:"Фаза 2 (теорија на LoRA) и проект 2 (LoRA од нула), продлабочени со варијантите и „LoRA Without Regret“.",
lessons:[
{t:"LoRA: равенката и иницијализацијата",
h:`<p>h = W₀x + (α/r)·B·A·x, W₀ замрзната, A е (r × d_in), B е (d_out × r). A се иницијализира случајно (Kaiming), B на нула, па на чекор 0 адаптерот е no-op. Параметри: r·(d_in + d_out) наместо d_in·d_out. За d = 4096 и r = 16: 131.072 наспроти 16,7 милиони, 0,8%.</p>
<p>Спојување: W = W₀ + (α/r)·B·A, нула доцнење при инференција. Неспоено: можеш да вчиташ повеќе адаптери на една база и да префрлаш, или да сервираш стотици адаптери истовремено (модул 14).</p>
<p><b>Каде:</b> на сите линеарни слоеви (q, k, v, o, gate, up, down). „LoRA Without Regret“ покажа дека attention-only е полоша дури и со ист број параметри, а MLP слоевите се најважни.</p>`},
{t:"Хиперпараметри: r, α, lr, batch, и што покажа „LoRA Without Regret“",
h:`<p><b>α/r скалирање</b>: со α = r скалата е 1. rsLoRA користи α/√r, што ја стабилизира големината на ажурирањето за поголеми рангови. <b>lr</b>: оптималниот за LoRA е околу 10 пати поголем од full fine-tuning и речиси не зависи од рангот (под 2 пати разлика меѓу r = 4 и r = 512).</p>
<p><b>Капацитет</b>: висок ранг учи како full fine-tuning, низок ранг заостанува кога ќе му снема капацитет. За SFT на мали сетови, r = 16 до 64 е доволно. За RL, дури r = 1 е доволно, затоа што RL носи малку информација по епизода.</p>
<p><b>Batch</b>: LoRA поднесува поголеми batch-ови полошо од full fine-tuning, а поголем ранг не ја затвора разликата. Држи ефективен batch умерен. <b>„Learns less, forgets less“</b>: LoRA помалку учи на нов домен (особено код и математика при continued pretraining), но помалку заборава. Затоа мериш и двете.</p>`},
{t:"Варијанти: што менуваат и кога вредат",
h:`<p><b>DoRA</b>: ја дели тежината на магнитуда и насока, LoRA се применува на насоката, магнитудата се учи посебно (<code>use_dora=True</code>). Често малку подобро при мал ранг, побавно. <b>PiSSA</b>: A и B се иницијализираат од главните сингуларни вектори на W₀ (<code>init_lora_weights="pissa"</code>), брза конвергенција. <b>OLoRA, EVA, CorDA</b>: други паметни иницијализации, EVA користи активации од твоите податоци.</p>
<p><b>LoRA+</b>: различен lr за A и B (B повисок), PEFT го нуди преку <code>create_loraplus_optimizer</code>. <b>AdaLoRA</b>: го распоредува рангот меѓу слоевите за време на тренингот. <b>VeRA</b>: заеднички случајни матрици, се учат само вектори за скалирање, многу помалку параметри. <b>IA³, prefix и prompt tuning</b>: уште помалку параметри, обично послаби за генеративни задачи.</p>
<p>Правило за практика: прво добра LoRA на сите слоеви со добро избран lr. Варијантите ги пробуваш во контролиран експеримент, со ист буџет, повеќе seed-ови. Многу „подобрувања“ од трудови исчезнуваат кога lr на базната LoRA е добро наштиман.</p>`}
],
code:{t:"LoRALinear од нула, споредба со PEFT, спојување, rsLoRA и DoRA", file:"m09.py"},
ex:[
["основно","Пресметај ги параметрите за LoRA r = 16 на сите линеарни слоеви на Qwen3-0.6B и провери со print_trainable_parameters()."],
["напредно","Имплементирај rsLoRA во твојата класа и спореди loss криви за r = 8, 64, 256 со α/r и α/√r."],
["напредно","Имплементирај DoRA во чист PyTorch (магнитуда + насока) и спореди со use_dora=True."],
["експертско","Контролиран експеримент: LoRA, DoRA и PiSSA на иста задача, ист lr sweep (3 вредности), 3 seed-а. Дали разликата преживува кога lr е наштиман за секоја?"]
],
proj:{t:"Проект 2+: LoRA од нула и варијанти", goal:"Проект 2 од планот, плус rsLoRA и DoRA.", steps:["Чекорите од проект 2: LoRALinear, замена на слоеви, чекор 0 allclose, тренинг, споредба со PEFT","Прошири на all-linear и спореди со q,v","Додај rsLoRA и DoRA во твојата класа","merge() и проверка дека излезот не се менува","Табела: параметри, VRAM, loss на чекор 200, за твоја LoRA, PEFT LoRA, DoRA, rsLoRA"], deliver:"lora.py, тестови, табела и графикон.", check:"Проверка „Проект 2“ во самопроверката."},
read:[
["LoRA (труд)","https://arxiv.org/abs/2106.09685","делови 1, 4 и 7"],
["LoRA Without Regret (Thinking Machines)","https://thinkingmachines.ai/blog/lora/","rank, lr, batch, RL"],
["LoRA Learns Less and Forgets Less","https://arxiv.org/abs/2405.09673","што губиш и што добиваш"],
["rsLoRA","https://arxiv.org/abs/2312.03732","α/√r"],
["DoRA","https://arxiv.org/abs/2402.09353","магнитуда и насока"],
["PiSSA","https://arxiv.org/abs/2404.02948","SVD иницијализација"],
["LoRA+","https://arxiv.org/abs/2402.12354","различен lr за A и B"],
["AdaLoRA","https://arxiv.org/abs/2303.10512","прилагодлив ранг"],
["VeRA","https://arxiv.org/abs/2310.11454","заеднички случајни матрици"],
["PEFT: LoRA developer guide","https://huggingface.co/docs/peft/developer_guides/lora","сите иницијализации и варијанти, со аргументи"],
["PEFT Quicktour","https://huggingface.co/docs/peft/quicktour","повеќе адаптери, зачувување"],
["PEFT: Model merging","https://huggingface.co/docs/peft/main/en/developer_guides/model_merging","спојување на повеќе адаптери (од фаза 3 на планот)"],
["TRL: LoRA Without Regret, готови поставки","https://huggingface.co/docs/trl/main/en/lora_without_regret","TRL верзијата на трудот (од фаза 3 на планот)"],
["Unsloth: LoRA Hyperparameters Guide","https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide","r 16–32, alpha = r или 2r, lr 2e-4, 1–3 епохи"]
],
vid:[["LoRA explained + PyTorch code from scratch (Umar Jamil)","https://www.youtube.com/watch?v=PXWYUTMt-AU"],["How to Implement LoRA with Hugging Face PEFT","https://www.youtube.com/watch?v=F29Y_y7g6IY"]],
q:[
["Зошто B се иницијализира на нула?","За адаптерот на чекор 0 да не го менува моделот",["За помалку меморија","За побрз lr","Така бара NF4"],"B·A = 0 на почеток."],
["Што менува rsLoRA?","Скалирањето е α/√r наместо α/r",["Рангот се менува за време на тренинг","A и B се споделени","Се тренира само магнитуда"],"Стабилизира поголеми рангови."],
["Што прави DoRA?","Ја дели тежината на магнитуда и насока и LoRA ја применува на насоката",["Ја квантизира тежината","Го менува рангот секоја епоха","Тренира само bias"],"use_dora=True во PEFT."],
["Како PiSSA ги иницијализира A и B?","Од главните сингуларни вектори на W₀",["Обете на нула","Случајно со Gaussian","Од градиентите"],"init_lora_weights=\"pissa\"."],
["Според „LoRA Without Regret“, оптималниот lr за LoRA:","Е околу 10 пати поголем од full fine-tuning и речиси не зависи од рангот",["Е ист како full fine-tuning","Расте со рангот линеарно","Е 100 пати помал"],"Помалку од 2× разлика меѓу r 4 и 512."],
["Каде да се стави LoRA за најдобар резултат?","На сите линеарни слоеви, особено MLP",["Само на q и v","Само на embedding","Само на последниот слој"],"Attention-only е полоша и со ист број параметри."],
["Колку ранг е доволен за RL според „LoRA Without Regret“?","Дури и r = 1 може да е доволно",["Најмалку 512","Мора full fine-tuning","Само r = 64"],"RL носи малку информација по епизода."],
["Што кажува „LoRA Learns Less and Forgets Less“?","LoRA помалку учи нов домен, но помалку заборава од full fine-tuning",["LoRA секогаш е подобра","LoRA заборава повеќе","Нема разлика"],"Затоа мериш и заборавање."]
]
},

{
n:10, lvl:"Специјализација", hours:14, title:"Квантизација и QLoRA",
goal:"Да знаеш како бројот бита влијае на меморијата, брзината и квалитетот, и да тренираш и извезуваш квантизирани модели.",
was:"Фаза 3 (QLoRA со PEFT и TRL) и проект 3 (класификатор на авијациски настани).",
lessons:[
{t:"Основи на квантизација",
h:`<p>Квантизација: x_q = round(x / s) + z, каде s е скала, z нулта точка. <b>Симетрична</b> (z = 0) и <b>асиметрична</b>. <b>Грануларност</b>: по тензор, по канал, по група (на пример 64 или 128 тежини делат скала). Помали групи значат помала грешка и малку повеќе меморија за скалите.</p>
<p><b>Outliers</b>: неколку канали во активациите на LLM имаат огромни вредности, па наивна int8 квантизација на активации го уништува моделот. LLM.int8() ги држи outlier каналите во fp16. Квантизација само на тежини (weight-only) е многу полесна и е стандард за инференција.</p>
<p><b>PTQ</b> (post-training) наспроти <b>QAT</b> (quantization-aware training): PTQ е брз, QAT дава подобар квалитет на многу ниски бита.</p>`},
{t:"NF4, QLoRA и меморијата",
h:`<p><b>NF4</b>: 16 нивоа поставени според квантилите на нормална распределба, затоа што тежините на невронските мрежи се приближно нормални. <b>Double quantization</b>: и скалите се квантизираат, заштеда околу 0,37 бита по параметар. <b>Paged optimizers</b>: состојбата на оптимизаторот се префрла на CPU кога VRAM е тесна.</p>
<p>QLoRA: базата е во NF4 и замрзната, пресметката се прави во bf16 (dequantize при forward), адаптерите се во bf16 и се тренираат. Градиентите минуваат низ квантизираната база до адаптерите.</p>
<p>Меморија за 7B во 4-bit: околу 3,5 до 4,5 GB тежини, плус адаптер, состојба на оптимизатор за адаптерот, и активации. Со gradient checkpointing и контекст 1024 до 2048 тоа собира на 8 GB. Unsloth додава оптимизирани кернели и помалку меморија, затоа ти е брз.</p>`},
{t:"Квантизација за инференција: GPTQ, AWQ, GGUF",
h:`<p><b>GPTQ</b>: квантизира слој по слој и ги компензира грешките со информација од втор ред (Hessian) на калибрациски податоци. <b>AWQ</b>: ги заштитува тежините што се важни според големината на активациите. <b>GGUF k-quants</b> (Q4_K_M, Q5_K_M, Q8_0) во llama.cpp: блоковска квантизација со различни бита за различни делови, стандард за Ollama.</p>
<p>Пајплајн за твојот модел: тренирај QLoRA → спој го адаптерот во bf16 база (не во 4-bit) → конвертирај во GGUF → квантизирај во Q4_K_M → евалуирај пак. Секогаш мери: квантизацијата може да ја оштети токму твојата задача (на пример точен JSON), иако општите бенчмарци изгледаат добро.</p>
<p>FP8 и FP4 (MXFP4, NVFP4) се новиот стандард за тренинг и инференција на нови GPU, gpt-oss е објавен со MXFP4 тежини за MoE слоевите.</p>`}
],
code:{t:"Квантизација во int8 и NF4 рачно, грешка по грануларност, QLoRA тренинг со TRL", file:"m10.py"},
ex:[
["основно","Квантизирај матрица 4096×4096 во int8 по тензор, по канал и по група 128. Табела со MSE."],
["напредно","Имплементирај NF4 lookup табела и спореди грешка со int4 униформна на нормално распределени тежини."],
["напредно","Измери VRAM и брзина на QLoRA тренинг за Qwen3-4B со и без gradient checkpointing, контекст 512, 1024, 2048."],
["експертско","Спој адаптер, конвертирај во GGUF Q4_K_M и Q8_0, и спореди точност по поле на твојот тест-сет за bf16, Q8_0 и Q4_K_M."]
],
proj:{t:"Проект 3+: класификатор на авијациски настани со QLoRA", goal:"Проект 3 од планот, со извоз и мерење на квантизација.", steps:["Чекорите од проект 3: шема, податоци, тест-сет од 150, baseline few-shot","QLoRA со r = 8, 32, 128 на модел од 3 до 4B (на пример Qwen3-4B)","Табела: точност по поле, важечки JSON, VRAM, време","Префрлање меѓу два адаптери со set_adapter","Спојување, GGUF Q4_K_M и Q8_0, евалуација во Ollama","Картичка за моделот"], deliver:"Код, табели, GGUF и картичка.", check:"Проверка „Проект 3“ во самопроверката."},
read:[
["QLoRA","https://arxiv.org/abs/2305.14314","NF4, double quantization, paged optimizers"],
["LLM.int8()","https://arxiv.org/abs/2208.07339","outliers во активациите"],
["GPTQ","https://arxiv.org/abs/2210.17323","PTQ од втор ред"],
["AWQ","https://arxiv.org/abs/2306.00978","activation-aware"],
["A Visual Guide to Quantization (Grootendorst)","https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization","најдобриот визуелен преглед"],
["Transformers: Quantization overview","https://huggingface.co/docs/transformers/quantization/overview","bitsandbytes, GPTQ, AWQ, GGUF, TorchAO"],
["bitsandbytes","https://huggingface.co/docs/bitsandbytes/index","4-bit и 8-bit"],
["llama.cpp","https://github.com/ggml-org/llama.cpp","GGUF и k-quants"],
["Unsloth Docs","https://unsloth.ai/docs","брза QLoRA на мал GPU"]
],
vid:[["QLoRA paper explained","https://www.youtube.com/watch?v=6l8GZDPbFn8"],["Quantization explained with PyTorch: PTQ, QAT (Umar Jamil)","https://www.youtube.com/watch?v=0VdNflU08yA"],["Fine-Tune Llama with QLoRA using SFT Trainer","https://www.youtube.com/watch?v=XOlyOWE4YaM"]],
q:[
["Зошто NF4 ги поставува нивоата според нормална распределба?","Тежините на невронските мрежи се приближно нормално распределени",["Затоа што е побрзо на CPU","Затоа што активациите се униформни","Случајно"],"Квантилите даваат еднаков број тежини по ниво."],
["Што е double quantization во QLoRA?","Квантизација и на скалите",["Двапати поголем ранг","Две копии од моделот","Квантизација на адаптерите"],"Заштеда околу 0,37 бита по параметар."],
["Во која прецизност се адаптерите во QLoRA?","bf16 (или fp16), и се тренираат",["4-bit","int8, замрзнати","fp64"],"Само базата е во NF4."],
["Зошто наивна int8 квантизација на активации го уништува LLM?","Неколку outlier канали имаат огромни вредности",["Активациите се секогаш нула","int8 не постои на GPU","Речникот е преголем"],"LLM.int8() ги држи outliers во fp16."],
["Што користи GPTQ за да ја намали грешката?","Информација од втор ред (Hessian) од калибрациски податоци",["Случаен шум","Само големина на тежини","Човечка оценка"],"Компензира грешка слој по слој."],
["Зошто адаптерот се спојува во bf16 база, а не во 4-bit, пред GGUF?","Спојување во 4-bit ја додава грешката на квантизацијата двапати",["4-bit база не постои","Спојувањето е побрзо во bf16","GGUF бара fp32 адаптер"],"Прво спој, па квантизирај еднаш."],
["Што е предноста на помали групи (на пример 64) при квантизација?","Помала грешка за малку повеќе меморија за скалите",["Помалку меморија од сè друго","Побрз тренинг","Нема предност"],"Секоја група има своја скала."],
["Зошто мериш твојата задача и по квантизација на GGUF?","Квантизацијата може да ја оштети токму твојата задача иако општите бенчмарци се добри",["GGUF секогаш е подобар","Затоа што Ollama ги менува тежините","Не мора"],"На пример точност на JSON полиња."]
]
}
);
