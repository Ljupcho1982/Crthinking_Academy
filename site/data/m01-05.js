(window.ACADEMY = window.ACADEMY || []).push(
{
n:1, lvl:"Основи", hours:10, title:"Python за ML инженеринг",
goal:"Да пишуваш Python како инженер што гради тренинг системи: чист, тестиран, повторлив и брз.",
was:"Ново. Претходно го немаше во планот.",
lessons:[
{t:"Моделот на податоци во Python и зошто ти е важен за PyTorch",
h:`<p>Сè во Python е објект со идентитет, тип и вредност. Кога ќе напишеш <code>model(x)</code>, Python всушност повикува <code>model.__call__(x)</code>, што во <code>nn.Module</code> ги извршува hooks и потоа <code>forward</code>. Кога ќе напишеш <code>dataset[i]</code>, тоа е <code>__getitem__</code>, а <code>len(dataset)</code> е <code>__len__</code>. Целиот PyTorch API е изграден врз овие протоколи, па ако ги знаеш, библиотеката престанува да биде магија.</p>
<p>Клучни протоколи: <code>__call__</code>, <code>__getitem__</code> и <code>__len__</code> (Dataset), <code>__iter__</code> и <code>__next__</code> (DataLoader), <code>__enter__</code> и <code>__exit__</code> (контекст менаџери како <code>torch.no_grad()</code> и <code>torch.autocast</code>), и <code>__repr__</code> за читливо печатење.</p>
<p>Мутабилност: листите, речниците и тензорите се менливи. Ако во функција промениш тензор „на место“ (<code>x.add_(1)</code>), го менуваш и оригиналот кај повикувачот. Ова е честа причина за тивки грешки во autograd.</p>`},
{t:"Генератори, декоратори, dataclasses и типови",
h:`<p><b>Генератори</b> (<code>yield</code>) даваат податоци еден по еден, без да ги чуваат сите во меморија. Така се чита JSONL од 20 GB ред по ред. <b>Декоратори</b> завиткуваат функција: <code>@torch.no_grad()</code>, <code>@torch.compile</code> и <code>@dataclass</code> се декоратори.</p>
<p><b>Dataclasses</b> се стандардниот начин да се чува конфигурација на експеримент: <code>@dataclass(frozen=True) class TrainConfig: lr: float = 2e-4</code>. Со <code>frozen=True</code> никој не може тајно да го смени lr во средина на тренинг. Конфигурацијата се вчитува од YAML и се зачувува покрај секој checkpoint.</p>
<p><b>Type hints</b> (<code>def step(batch: dict[str, Tensor]) -&gt; float</code>) не се проверуваат при извршување, но алатки како mypy и pyright фаќаат грешки пред да потрошиш час GPU. Во ML код типовите се најкорисни за формите на тензорите, напиши ги во коментар или docstring: <code># x: (B, T, C)</code>.</p>`},
{t:"Повторливост, пакети, тестови и брзина",
h:`<p><b>Средина:</b> <code>uv</code> е денес најбрзиот начин да се креира виртуелна средина и да се заклучат верзиите (<code>uv init</code>, <code>uv add torch transformers</code>, <code>uv lock</code>). Секој проект има <code>pyproject.toml</code> и lock фајл, па истиот код утре дава истите верзии.</p>
<p><b>Seed:</b> <code>random.seed</code>, <code>numpy.random.seed</code> и <code>torch.manual_seed</code> заедно. Целосна детерминистичност на GPU бара и <code>torch.use_deterministic_algorithms(True)</code>, што е побавно, па го користиш кога дебагираш.</p>
<p><b>Тестови:</b> со <code>pytest</code> тестираш дека LoRA слојот на чекор 0 дава ист излез, дека парсерот за METAR е точен и дека формите се точни. Тест од три реда заштедува ден дебагирање.</p>
<p><b>Брзина:</b> Python јамка над елементи е 100 до 1000 пати побавна од векторизирана операција. Правило: нема <code>for</code> над елементи од тензор. Мери со <code>time.perf_counter()</code> или <code>cProfile</code> пред да оптимизираш.</p>`}
],
code:{t:"Конфигурација, seed, тајмер и генератор за JSONL", file:"m01.py"},
ex:[
["основно","Напиши dataclass TrainConfig со 8 полиња (model, lr, r, alpha, epochs, batch, seed, out_dir), вчитај го од YAML и испечати го."],
["основно","Напиши генератор што чита JSONL ред по ред и прескокнува неважечки редови, броејќи колку се прескокнати."],
["напредно","Напиши контекст менаџер Timer што мери време и, ако има CUDA, ја повикува torch.cuda.synchronize() пред мерењето. Објасни зошто без synchronize мерењето на GPU лаже."],
["експертско","Векторизирај: дадена е листа од 1 милион реченици со должини. Пресметај процентили на должина со NumPy и спореди време со чист Python. Запиши го односот."]
],
proj:{t:"Проект A: твој мал алат ml-kit", goal:"Пакет што ќе го користиш во сите следни проекти.", steps:["uv init ml-kit, структура src/mlkit, pyproject.toml","config.py: dataclass + вчитување од YAML и зачувување покрај checkpoint","seed.py: seed_everything(seed, deterministic=False)","timer.py: контекст менаџер со CUDA synchronize","io.py: генератор за JSONL и запишување во JSONL","tests/ со најмалку 6 pytest тестови, сите зелени","README со една команда за инсталација"], deliver:"GitHub репо ml-kit со тестови.", check:"Нов проект го почнуваш со uv add ml-kit и една линија за seed и конфигурација."},
read:[
["Python Data Model (официјална документација)","https://docs.python.org/3/reference/datamodel.html","специјалните методи, основа за nn.Module и Dataset"],
["Scientific Python Lectures","https://lectures.scientific-python.org/","NumPy, векторизација, профилирање"],
["NumPy: Broadcasting","https://numpy.org/doc/stable/user/basics.broadcasting.html","правилата што важат и за PyTorch тензори"],
["uv документација","https://docs.astral.sh/uv/","средини, lock фајлови, скрипти"],
["pytest документација","https://docs.pytest.org/en/stable/","fixtures и parametrize"]
],
vid:[],
q:[
["Што се повикува кога пишуваш <code>model(x)</code> за <code>nn.Module</code>?","<code>__call__</code>, што ги пушта hooks и потоа <code>forward</code>",["Директно <code>forward</code>, без ништо друго","<code>__init__</code> на моделот","<code>__getitem__</code>"],"Затоа никогаш не повикуваш model.forward(x) рачно: ги прескокнуваш hooks."],
["Зошто генератор за JSONL наместо <code>json.load</code> на цел фајл?","Чита ред по ред и не го чува целиот фајл во меморија",["Побрзо го парсира JSON","Автоматски ги отстранува дупликатите","Затоа што json.load не работи со UTF-8"],"Мемориската цена е еден ред, без разлика колку е голем фајлот."],
["Што добиваш со <code>@dataclass(frozen=True)</code> за конфигурација?","Полињата не можат да се сменат по создавањето",["Побрзо извршување","Автоматско зачувување во YAML","Проверка на типовите при извршување"],"Конфигурацијата на експеримент треба да е непроменлива за да е повторлив."],
["Што прави <code>x.add_(1)</code> во функција, ако x е аргумент?","Го менува истиот тензор што го има и повикувачот",["Создава копија и ја менува","Ништо, ако не се врати","Фрла грешка"],"Операциите со _ на крајот се in-place."],
["Зошто мерењето време на GPU бара <code>torch.cuda.synchronize()</code>?","CUDA операциите се асинхрони, па без синхронизација мериш само праќање на работата",["За да се исчисти меморијата","За да се исклучи autograd","Затоа што time.time не работи на Linux"],"Кернелите се ставаат во редица и Python продолжува веднаш."],
["Што го прави проектот повторлив по верзии на библиотеки?","Lock фајл (на пример uv.lock) покрај pyproject.toml",["README со листа на библиотеки","pip install без верзии","Docker без верзии"],"Lock фајлот ги фиксира точните верзии и на зависностите."],
["Кое правило за брзина важи за тензори?","Без Python јамка над елементи, користи векторизирани операции",["Секогаш користи Python листи наместо тензори","Секогаш користи float64","Јамките се побрзи на GPU"],"Векторизацијата е 100 до 1000 пати побрза."],
["Која комбинација поставува seed за повторливост?","<code>random.seed</code>, <code>np.random.seed</code> и <code>torch.manual_seed</code>",["Само <code>torch.manual_seed</code>","Само променлива PYTHONHASHSEED","Seed не е потребен ако batch е фиксен"],"Секоја библиотека има свој генератор на случајни броеви."]
]
},

{
n:2, lvl:"Основи", hours:12, title:"Математика за длабоко учење",
goal:"Да ја читаш математиката во труд за LLM без да застанеш: матрици, ранг, извод, веројатност, оптимизација.",
was:"Ново. Темелот за равенката на LoRA и за loss функциите.",
lessons:[
{t:"Линеарна алгебра: матрици, ранг и SVD",
h:`<p>Секој слој во LLM е матрично множење: <code>y = x W^T</code>, каде x е (B, T, d_in), а W е (d_out, d_in). Бројот на FLOPs е околу 2·B·T·d_in·d_out. Ова е основата на сè што подоцна ќе мериш.</p>
<p><b>Ранг</b> е бројот на независни насоки во матрицата. Матрица со ранг r може да се запише како производ B·A, каде B е (d_out × r), а A е (r × d_in). Тоа е токму идејата на LoRA: промената ΔW за fine-tuning има мал ефективен ранг, па ја учиме како B·A со r многу помал од d.</p>
<p><b>SVD</b>: секоја матрица W = U Σ V^T. Ако ги задржиш само r најголеми сингуларни вредности, добиваш најдобра апроксимација со ранг r (теорема на Eckart и Young). PiSSA ја користи токму оваа идеја за иницијализација на LoRA.</p>`},
{t:"Извод, chain rule и градиенти на матрици",
h:`<p>Backpropagation е chain rule применет на граф од операции. За y = f(g(x)), dy/dx = f'(g(x))·g'(x). Autograd ги чува меѓурезултатите од forward за да ги искористи во backward, затоа активациите трошат меморија.</p>
<p>Важни резултати што се враќаат постојано: за y = xW^T, градиентот по W е (dL/dy)^T·x, а по x е (dL/dy)·W. За softmax со cross-entropy, градиентот по logits е едноставно <code>softmax(z) − onehot(y)</code>. Затоа оваа комбинација е толку стабилна и брза.</p>
<p>Проверка со конечни разлики: (f(x+h) − f(x−h)) / 2h треба да се совпадне со аналитичкиот градиент до околу 1e-6 во float64. <code>torch.autograd.gradcheck</code> го прави ова автоматски.</p>`},
{t:"Веројатност, информација и оптимизација",
h:`<p><b>Cross-entropy</b> е просечната негативна log-веројатност на точниот токен. Loss од 2,0 значи дека моделот во просек му дава на точниот токен веројатност околу e^−2 ≈ 0,135. <b>Perplexity</b> = e^loss, „на колку токени моделот се двоуми“. Почетниот loss на моделот со речник V е околу ln(V).</p>
<p><b>KL дивергенција</b> мери колку една распределба се разликува од друга. Се појавува во RLHF (казна за оддалечување од референтниот модел), во DPO и во дестилација.</p>
<p><b>Нумеричка стабилност:</b> softmax се пресметува како exp(z − max(z)), а log-sum-exp исто така со одземање на максимумот. Без тоа, exp(1000) е inf.</p>
<p><b>Оптимизација:</b> SGD → momentum → Adam (прв и втор момент, корекција на bias) → AdamW (weight decay одделен од градиентот). Adam чува 2 дополнителни броја по параметар, па за full fine-tuning меморијата на оптимизаторот е 2× параметрите, во fp32. LoRA го намалува ова драстично, затоа што се тренираат малку параметри.</p>`}
],
code:{t:"SVD апроксимација, стабилен softmax и проверка на градиент во NumPy", file:"m02.py"},
ex:[
["основно","Пресметај на хартија FLOPs за еден линеарен слој 4096→11008 со B=8, T=2048."],
["основно","Докажи дека производ B·A, каде B е (d×r), а A е (r×d), има ранг најмногу r."],
["напредно","Изведи го градиентот на cross-entropy по logits и потврди го нумерички со конечни разлики."],
["експертско","Земи случајна матрица и матрица со брзо опаѓачки сингуларни вредности. Нацртај грешка на апроксимација по ранг r за двете. Што ти кажува тоа за тоа кога LoRA со мал r е доволна?"]
],
proj:{t:"Проект B: математички тетратка за LoRA", goal:"Да ја видиш со бројки зошто нискиот ранг работи.", steps:["Имплементирај softmax, log_softmax и cross-entropy стабилно во NumPy","Gradient check за линеарен слој и за cross-entropy, грешка под 1e-6","SVD апроксимација на матрица 512×512 за r = 1, 4, 16, 64, график на Frobenius грешка","Пресметај параметри и меморија за Adam за full fine-tuning и за LoRA r=16 на модел од 4B"], deliver:"Notebook со графици и табела.", check:"Можеш да објасниш зошто ΔW може да има мал ранг, иако W има полн ранг."},
read:[
["Mathematics for Machine Learning (бесплатна книга)","https://mml-book.github.io/","поглавја 2, 4, 5 и 6"],
["The Matrix Calculus You Need For Deep Learning","https://explained.ai/matrix-calculus/","градиенти на матрици"],
["Dive into Deep Learning","https://d2l.ai/","додатокот за математика и оптимизација"]
],
vid:[["Anthropic Researcher Explains How LLMs Are Built and Trained (Matthew Berman и Jeremy Berman, 2026): од 2:13 до 11:37: невронска мрежа како параметри и функција на загуба","https://www.youtube.com/watch?v=Sjdvu4nHfDk&t=133s"],["Essence of linear algebra (3Blue1Brown, плејлиста)","https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab"]],
q:[
["Колку параметри има LoRA со r = 8 на матрица 1024 × 4096 (d_out × d_in)?","40.960",["32.768","4.194.304","8.192"],"B е 1024×8, A е 8×4096: 8.192 + 32.768 = 40.960."],
["Колкав е најголемиот можен ранг на B·A, каде B е (d × r), а A е (r × d)?","r",["d","d·r","2r"],"Рангот на производ не е поголем од најмалиот внатрешен ранг."],
["Што кажува теоремата на Eckart и Young?","Скратената SVD со r најголеми сингуларни вредности е најдобрата апроксимација со ранг r",["Секоја матрица има ранг 1","SVD е секогаш побрза од QR","Сингуларните вредности се секогаш цели броеви"],"На тоа се потпира PiSSA иницијализацијата."],
["Градиентот на softmax + cross-entropy по logits е:","softmax(z) − onehot(y)",["onehot(y) − z","log softmax(z)","exp(z)"],"Затоа оваа комбинација е стабилна и евтина."],
["Модел со речник од 50.000 токени, неистрениран. Колкав е почетниот loss?","Околу ln(50.000) ≈ 10,8",["Околу 0","Околу 1","Околу 50.000"],"Еднаква веројатност 1/V за секој токен."],
["Зошто softmax се пресметува со exp(z − max(z))?","За да не се добие overflow, а резултатот е ист",["За да се добие поголема веројатност","За да се намали речникот","Затоа што max(z) е секогаш 0"],"Константа одземена од сите logits не го менува softmax."],
["Колку дополнителна меморија чува Adam по параметар?","Два броја: прв и втор момент",["Ниеден","Еден број","Целиот градиент од сите чекори"],"Затоа full fine-tuning со Adam троши многу меморија."],
["Што е разликата меѓу Adam и AdamW?","AdamW го одвојува weight decay од ажурирањето со градиентот",["AdamW нема momentum","AdamW работи само на GPU","Нема разлика"],"Loshchilov и Hutter: decoupled weight decay."]
]
},

{
n:3, lvl:"Основи", hours:14, title:"PyTorch внатре: тензори, autograd, меморија и брзина",
goal:"Да знаеш што PyTorch прави под хаубата: формите, меморијата, градиентите и каде заминува времето.",
was:"Фаза 1 (PyTorch основи), сега подлабоко: autograd, mixed precision, профилирање, torch.compile.",
lessons:[
{t:"Тензори: shape, stride, dtype, device",
h:`<p>Тензор е поглед (view) врз меморија: има storage, shape, stride и offset. <code>x.view</code>, <code>x.transpose</code> и <code>x[:, 0]</code> не копираат податоци, туку менуваат stride. Затоа по <code>transpose</code> понекогаш мора <code>.contiguous()</code> пред <code>view</code>.</p>
<p><b>dtype</b>: fp32 (4 бајта), bf16 и fp16 (2 бајта), int8 (1 бајт), а 4-bit се пакува две вредности во бајт. bf16 го има истиот опсег како fp32, со помала прецизност, па ретко дава overflow. fp16 има помал опсег и бара GradScaler.</p>
<p><b>Device</b>: операциите се извршуваат таму каде што е тензорот. Префрлањето CPU↔GPU е скапо. <code>pin_memory=True</code> во DataLoader и <code>.to(device, non_blocking=True)</code> го забрзуваат.</p>
<p><b>Broadcasting</b> и <b>einsum</b>: attention како <code>torch.einsum("bhqd,bhkd-&gt;bhqk", q, k)</code> е почитливо од низа transpose. Библиотеката einops (<code>rearrange</code>) е стандард во истражувачки код.</p>`},
{t:"Autograd: графот, leaf тензори и сопствени функции",
h:`<p>Секоја операција со тензор со <code>requires_grad=True</code> додава јазол во графот (<code>grad_fn</code>). <code>loss.backward()</code> оди наназад и ги собира градиентите во <code>.grad</code> на leaf тензорите. Градиентите се <b>собираат</b> (се додаваат), затоа <code>zero_grad</code>, и затоа gradient accumulation работи без посебен код.</p>
<p>Замрзнување: <code>p.requires_grad_(False)</code> значи дека за тој параметар нема градиент и нема состојба во оптимизаторот. Ова е цела тајна на меморијата на LoRA.</p>
<p>Сопствена операција: класа што наследува <code>torch.autograd.Function</code> со <code>forward(ctx, ...)</code> и <code>backward(ctx, grad_out)</code>. Со <code>ctx.save_for_backward</code> чуваш што ти треба. Проверуваш со <code>torch.autograd.gradcheck</code> во float64.</p>
<p><b>Gradient checkpointing</b> не ги чува активациите, туку ги пресметува повторно во backward. Се троши околу 30% повеќе време, а се штеди многу меморија. Во HF: <code>model.gradient_checkpointing_enable()</code>.</p>`},
{t:"Меморија и брзина: каде заминуваат GPU и времето",
h:`<p>Меморија при тренинг = тежини + градиенти + состојба на оптимизатор + активации + привремени бафери. За модел од 1B во fp32 со Adam: 4 + 4 + 8 = 16 GB само за првите три, пред активациите. Затоа на 8 GB VRAM се прави LoRA или QLoRA, не full fine-tuning.</p>
<p>Мерење: <code>torch.cuda.max_memory_allocated()</code>, <code>torch.cuda.memory_summary()</code> и memory snapshot (<code>torch.cuda.memory._record_memory_history()</code>) со визуелизација на pytorch.org/memory_viz.</p>
<p><b>Mixed precision</b>: <code>torch.autocast("cuda", dtype=torch.bfloat16)</code> ги пушта matmul во bf16, а редукциите во fp32. <b>torch.compile</b> ги спојува операциите во помалку кернели, често 1,3 до 2 пати побрзо на тренинг. <b>Профилирање</b> со <code>torch.profiler</code> покажува дали си ограничен од пресметка, меморија или од Python.</p>`}
],
code:{t:"Stride и view, сопствена autograd функција, gradcheck и мерење меморија", file:"m03.py"},
ex:[
["основно","Направи тензор 4×6, транспонирај го и покажи дека <code>is_contiguous()</code> е False. Што се случува со <code>.view(-1)</code>?"],
["напредно","Напиши SiLU како autograd.Function и провери со gradcheck. Спореди брзина со F.silu."],
["напредно","Измери VRAM за MLP со 8 слоја со и без gradient checkpointing, и со и без autocast."],
["експертско","Профилирај еден тренинг чекор со torch.profiler, најди ги трите најскапи операции и пробај torch.compile. Запиши го забрзувањето."]
],
proj:{t:"Проект C: профил на тренинг чекор", goal:"Извештај што покажува каде заминува меморијата и времето во еден чекор.", steps:["Мал трансформер (4 слоја, d=512) и синтетички batch","Табела VRAM: fp32, bf16 autocast, со checkpointing, со torch.compile","Профил со torch.profiler, топ 10 операции","Сопствена autograd функција за една операција, gradcheck зелен","Еден параграф: што би сменил за да собере 2× поголем batch"], deliver:"Скрипта, табела и trace од профилерот.", check:"Можеш од табелата да предвидиш колку VRAM ќе треба за двоен batch."},
read:[
["PyTorch: Learn the Basics","https://pytorch.org/tutorials/beginner/basics/intro.html","ако сакаш брз повтор"],
["Hugging Face LLM Course, поглавја 1–3","https://huggingface.co/learn/llm-course/en/chapter3/1","Transformers, Trainer и сопствена петља (од фаза 2 на планот)"],
["Autograd mechanics (PyTorch notes)","https://docs.pytorch.org/docs/stable/notes/autograd.html","како работи графот"],
["PyTorch internals (Edward Yang)","http://blog.ezyang.com/2019/05/pytorch-internals/","stride, storage, dispatcher"],
["Automatic Mixed Precision","https://docs.pytorch.org/docs/stable/amp.html","autocast и GradScaler"],
["Introduction to torch.compile","https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html","кога и колку помага"],
["PyTorch Profiler","https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html","мерење на операции"],
["Understanding GPU Memory 1","https://pytorch.org/blog/understanding-gpu-memory-1/","memory snapshot"]
],
vid:[["Building micrograd (Karpathy)","https://www.youtube.com/watch?v=VMj-3S1tku0"],["Building makemore Part 3: Activations & Gradients (Karpathy)","https://www.youtube.com/watch?v=P6sfmUTpUmc"]],
q:[
["Што прави <code>x.transpose(0, 1)</code> со меморијата?","Ништо не копира, ги менува само stride",["Ги копира податоците во нов редослед","Го префрла тензорот на CPU","Го претвора во contiguous"],"Затоа понекогаш треба .contiguous() пред .view()."],
["Зошто bf16 ретко дава overflow, а fp16 почесто?","bf16 има ист опсег на експонент како fp32",["bf16 има поголема прецизност од fp32","fp16 користи 4 бајта","bf16 работи само на CPU"],"bf16 жртвува прецизност, не опсег."],
["Што значи <code>requires_grad_(False)</code> за параметар при тренинг?","Нема градиент и нема состојба во оптимизаторот за него",["Се тренира побавно","Се квантизира на 4 бита","Се брише од моделот"],"Тоа е основата на меморијата на LoRA."],
["Модел од 1B во fp32 со Adam, без активации. Колку GB?","Околу 16 GB (тежини 4 + градиенти 4 + Adam 8)",["Околу 4 GB","Околу 2 GB","Околу 64 GB"],"Затоа 8 GB VRAM не собира full fine-tuning на 1B со Adam во fp32."],
["Што добиваш со gradient checkpointing?","Помалку меморија за активации за сметка на околу 30% повеќе време",["Побрз тренинг и повеќе меморија","Автоматско зачувување checkpoint на диск","Помал loss"],"Активациите се пресметуваат повторно во backward."],
["Со што проверуваш сопствена autograd.Function?","<code>torch.autograd.gradcheck</code> во float64",["Со model.eval()","Со torch.compile","Со print(grad)"],"gradcheck споредува со конечни разлики."],
["Зошто градиентите се собираат по <code>backward()</code>?","Тоа овозможува gradient accumulation, но бара zero_grad меѓу чекорите",["Тоа е грешка во PyTorch","За да се заштеди меморија","Затоа што оптимизаторот ги брише"],"Собирањето е намерно."],
["Што најчесто добиваш со <code>torch.compile</code>?","Спојување на операции во помалку кернели и забрзување",["Помал модел на диск","Подобар loss","Автоматска квантизација"],"Брзината зависи од моделот, мери ја."]
]
},

{
n:4, lvl:"Основи", hours:12, title:"Тренинг петља, оптимизатори и распоред на learning rate",
goal:"Сам да напишеш професионална тренинг петља: AdamW, warmup и cosine, accumulation, clipping, checkpoint и продолжување.",
was:"Фаза 1 (тренинг петља), сега со распоред на lr, accumulation и продолжување од checkpoint.",
lessons:[
{t:"Анатомија на чекорот",
h:`<p>Еден чекор: <code>zero_grad(set_to_none=True)</code> → forward во autocast → loss / accum_steps → <code>backward()</code> → (на секои accum_steps) <code>clip_grad_norm_</code> → <code>optimizer.step()</code> → <code>scheduler.step()</code>. Делењето на loss со accum_steps е важно: без него ефективниот lr е accum_steps пати поголем.</p>
<p><b>Ефективен batch</b> = per_device_batch × број на GPU × accum_steps. За LoRA, „LoRA Without Regret“ препорачува ефективен batch под 32.</p>
<p><b>Gradient clipping</b> ја ограничува нормата на сите градиенти заедно (обично 1,0). Функцијата ја враќа нормата пред сечењето: логирај ја, тоа е <code>grad_norm</code> што подоцна ќе го читаш на графиците.</p>`},
{t:"Learning rate: warmup, cosine и зошто тоа е најважниот хиперпараметар",
h:`<p>На почеток статистиките на Adam се празни и големите чекори ги растураат тежините. <b>Warmup</b> (линеарен раст на lr во првите 1 до 5% од чекорите) го решава тоа. Потоа <b>cosine decay</b> до околу 10% од максимумот, или WSD (warmup, stable, decay) што го користат многу современи модели.</p>
<p>Ако имаш време за еден експеримент со хиперпараметри, тоа е lr sweep на логаритамска скала (на пример 1e-5, 3e-5, 1e-4, 3e-4, 1e-3). Типични вредности: full fine-tuning околу 1e-5, LoRA околу 1e-4 до 2e-4, pretraining на мал модел околу 3e-4 до 1e-3.</p>
<p><b>Weight decay</b> 0 до 0,1. Не се применува на bias и норми. За LoRA обично 0.</p>`},
{t:"Checkpoint, продолжување и логирање",
h:`<p>Checkpoint што може да продолжи мора да ги има: тежините (или само адаптерот), состојбата на оптимизаторот, scheduler, чекорот, состојбата на генераторите на случајни броеви и конфигурацијата. Без состојбата на оптимизаторот, продолжувањето е нов тренинг со погрешен warmup.</p>
<p>Зачувувај атомски: прво во <code>ckpt.tmp</code>, па <code>os.replace</code>. Ако процесот падне при пишување, стариот checkpoint останува цел. Ова е задолжително на кластери со прекини.</p>
<p>Логирај на секои N чекори: loss, grad_norm, lr, токени во секунда, VRAM. Евалуирај на фиксен validation сет на секои M чекори. TensorBoard или Weights &amp; Biases.</p>`}
],
code:{t:"Целосна тренинг петља со warmup и cosine, accumulation, clipping и атомски checkpoint", file:"m04.py"},
ex:[
["основно","Нацртај го lr по чекор за warmup 100 и cosine до 1000 чекори."],
["напредно","Покажи експериментално дека accum_steps=4 со batch 8 дава речиси ист градиент како batch 32 (спореди норми)."],
["напредно","Прекини тренинг на чекор 500 и продолжи. Покажи дека кривата на loss е иста како без прекин, со ист seed."],
["експертско","Направи lr sweep со 6 вредности на мал модел, по 2 seed-а. Нацртај финален loss по lr на лог оска и означи го оптимумот."]
],
proj:{t:"Проект D: тренинг петља што не паѓа", goal:"Петља што ќе ја користиш во проектите 1 и 2.", steps:["train.py со конфигурација од YAML (од ml-kit)","AdamW, warmup + cosine, accumulation, clipping, autocast","Атомски checkpoint со оптимизатор, scheduler и RNG","Продолжување со --resume, докажано со графикон","Логирање во TensorBoard: loss, grad_norm, lr, tokens/s, VRAM"], deliver:"Репо со train.py и графикон прекин и продолжување.", check:"Kill -9 во средина на тренинг и продолжување без да се изгуби ниту еден чекор."},
read:[
["A Recipe for Training Neural Networks (Karpathy)","https://karpathy.github.io/2019/04/25/recipe/","методот, не само кодот"],
["Deep Learning Tuning Playbook (Google)","https://github.com/google-research/tuning_playbook","како систематски се бираат хиперпараметри"],
["Neural Networks: Zero to Hero","https://karpathy.ai/zero-to-hero.html","лекции 2 до 5, makemore"]
],
vid:[["Anthropic Researcher Explains How LLMs Are Built and Trained (Matthew Berman и Jeremy Berman, 2026): од 11:37 до 24:53: тренинг, backward во PyTorch и learning rate","https://www.youtube.com/watch?v=Sjdvu4nHfDk&t=697s"],["Building makemore Part 3: Activations & Gradients (Karpathy)","https://www.youtube.com/watch?v=P6sfmUTpUmc"],["Let's reproduce GPT-2 (124M) (Karpathy)","https://www.youtube.com/watch?v=l8pRSuU81PU"]],
q:[
["Зошто loss се дели со accum_steps?","Без тоа собраните градиенти се accum_steps пати поголеми",["За да loss изгледа помал на графикот","За да се заштеди меморија","Тоа го бара AdamW"],"Градиентите се собираат низ backward повиците."],
["4 GPU, batch 4 по GPU, accumulation 2. Ефективен batch?","32",["16","8","4"],"4 × 4 × 2 = 32."],
["Што враќа <code>clip_grad_norm_</code>?","Нормата на градиентите пред сечењето",["Новиот learning rate","Бројот на исечени параметри","Ништо"],"Таа бројка се логира како grad_norm."],
["Зошто warmup на почеток?","Статистиките на Adam уште не се стабилни, па големите чекори се ризични",["За да се загрее GPU","За да се вчитаат податоците","За да се намали речникот"],"Warmup ги спречува раните скокови."],
["Што мора да има checkpoint за вистинско продолжување?","Тежини, состојба на оптимизатор, scheduler, чекор и RNG состојби",["Само тежините","Само конфигурацијата","Само loss"],"Без оптимизаторот продолжувањето е нов тренинг."],
["Зошто checkpoint се пишува прво во .tmp па <code>os.replace</code>?","За ако процесот падне при пишување, стариот checkpoint да остане цел",["Побрзо е","За помал фајл","Така бара PyTorch"],"os.replace е атомски на истиот диск."],
["Типичен lr за LoRA на 1B до 8B модел?","Околу 1e-4 до 2e-4",["Околу 1e-1","Околу 1e-7","Секогаш 1,0"],"Околу 10 пати повеќе од full fine-tuning."],
["На која скала правиш lr sweep?","Логаритамска",["Линеарна од 0 до 1","Само две вредности","Случајни вредности без ред"],"lr се менува по редови на големина."]
]
},

{
n:5, lvl:"Јадро", hours:10, title:"Токенизација и декодирање",
goal:"Да знаеш како текстот станува токени и како токените стануваат текст, со посебен фокус на македонскиот.",
was:"Фаза 0 и проект 0, проширени со BPE од нула, chat templates и методи на семплирање.",
lessons:[
{t:"BPE, byte-level и SentencePiece",
h:`<p><b>BPE</b>: почнуваш од бајти или знаци и постојано ги спојуваш најчестите соседни парови во нов токен, додека не стигнеш до големина на речник (на пример 32.000 до 256.000). <b>Byte-level BPE</b> (GPT-2, Llama 3, Qwen) почнува од 256 бајти, па нема непознат знак, но кирилицата е 2 бајта по буква во UTF-8.</p>
<p><b>SentencePiece</b> (Unigram или BPE) го третира текстот како низа знаци со празно место како симбол ▁. Gemma и многу мултијазични модели го користат.</p>
<p><b>Fertility</b> = токени по збор. За англиски кај добар токенизатор е околу 1,3. За македонски често е 2 до 4, што значи дека контекстот се полни побрзо, тренингот е поскап по реченица и моделот учи потешко. Ова е важна бројка за тебе: измери ја за секој модел што го избираш.</p>`},
{t:"Специјални токени и chat templates",
h:`<p>Instruct моделите очекуваат точен формат со специјални токени за улоги, на пример <code>&lt;|im_start|&gt;user ... &lt;|im_end|&gt;</code> кај Qwen. <code>tokenizer.apply_chat_template(messages, add_generation_prompt=True)</code> го гради тој формат од шаблонот (Jinja) што е во tokenizer_config.json.</p>
<p>Најчеста тивка грешка во fine-tuning: различен шаблон при тренинг и при инференција, или заборавен EOS токен, па моделот не знае кога да запре. Втора: падинг токенот е ист како EOS и loss маската го крие EOS, па моделот никогаш не учи да заврши.</p>
<p>Моделите со „thinking“ (на пример Qwen3) имаат дополнителни ознаки за размислување, а шаблонот има прекинувач (<code>enable_thinking</code>). Кога тренираш, мора да одлучиш дали твоите податоци имаат размислување и да го користиш истиот режим при евалуација.</p>`},
{t:"Декодирање: greedy, temperature, top-k, top-p, min-p",
h:`<p>Моделот дава logits за целиот речник. <b>Temperature</b> ги дели logits пред softmax: под 1 изостра, над 1 израмни. <b>Top-k</b> ги задржува само k најверојатни. <b>Top-p</b> (nucleus) го задржува најмалиот сет со збирна веројатност p. <b>Min-p</b> задржува токени чија веројатност е барем p пати максималната, што подобро се прилагодува на сигурноста на моделот.</p>
<p><b>Greedy</b> (temperature 0) е детерминистички и добар за структуриран излез како JSON. <b>Beam search</b> ретко се користи за чет. За задачи со проверлив одговор (METAR, математика) семплираш повеќе одговори и избираш со проверувач, тоа е основата на модулите 8 и 11.</p>
<p>Repetition penalty, stop sequences и max_new_tokens се последната линија одбрана од бесконечни одговори.</p>`}
],
code:{t:"Fertility по модели, BPE од нула и top-p / min-p семплирање", file:"m05.py"},
ex:[
["основно","Измери fertility (токени по збор) за 5 македонски и 5 англиски реченици кај 3 модели (Qwen3, Gemma, Llama или SmolLM3)."],
["напредно","Истренирај свој BPE со речник 4.000 на македонски текст и спореди fertility со Qwen3 на истите реченици."],
["напредно","Направи chat template рачно со f-string и потврди дека е идентичен со apply_chat_template (до токен)."],
["експертско","Имплементирај min-p семплирање и спореди разновидност (уникатни 3-грами) со top-p на 50 генерирања."]
],
proj:{t:"Проект 0+: внатрешноста на модел и македонскиот токенизатор", goal:"Проект 0 од планот, проширен со твој BPE.", steps:["Чекорите од проект 0: токени МК и EN, топ 5 следни токени, temperature 0, 0,7 и 1,5","Fertility табела за 3 до 4 модели","Твој BPE со минимален код (по minbpe), тренинг на 1 до 5 MB македонски текст","Споредба: колку токени заштедува твојот BPE на македонски","README со три наоди и што значи ова за избор на модел за МК"], deliver:"Notebook, табела и README.", check:"Проверка „Проект 0“ во самопроверката и испитот на овој модул."},
read:[
["LLM Course, поглавје 1: Transformer models (Hugging Face)","https://huggingface.co/learn/llm-course/chapter1/1","pipeline() и encoder наспроти decoder (од фаза 0 на планот)"],
["LLM Course, поглавје 6: Tokenizers (Hugging Face)","https://huggingface.co/learn/llm-course/chapter6/1","BPE, WordPiece, Unigram"],
["SentencePiece (труд)","https://arxiv.org/abs/1808.06226","токенизација независна од јазик"],
["minbpe (Karpathy)","https://github.com/karpathy/minbpe","минимален BPE за учење"],
["How to generate text (Hugging Face blog)","https://huggingface.co/blog/how-to-generate","методи на декодирање"]
],
vid:[["Anthropic Researcher Explains How LLMs Are Built and Trained (Matthew Berman и Jeremy Berman, 2026): од 24:53 до 35:27: јазичен модел како веројатност за следниот токен","https://www.youtube.com/watch?v=Sjdvu4nHfDk&t=1493s"],["Let's build the GPT Tokenizer (Karpathy)","https://www.youtube.com/watch?v=zduSFxRajkE"],["Large Language Models explained briefly (3Blue1Brown)","https://www.youtube.com/watch?v=LPZh9BOjkQs"]],
q:[
["Што е предноста на byte-level BPE?","Нема непознат знак, секој текст се кодира",["Секогаш дава помалку токени за македонски","Нема потреба од речник","Работи без тренинг"],"Почнува од 256 бајти."],
["Fertility на македонски кај даден модел е 3,5, а на англиски 1,3. Што следи?","Македонскиот текст го полни контекстот околу 2,7 пати побрзо",["Моделот е подобар на македонски","Нема разлика за тренинг","Треба поголем learning rate"],"Повеќе токени по збор значи повеќе пресметка и пократок ефективен контекст."],
["Најчеста тивка грешка со chat template при fine-tuning?","Различен шаблон при тренинг и инференција",["Премал learning rate","Премногу епохи","Предолг system prompt"],"Моделот гледа различен формат и паѓа без очигледна причина."],
["Зошто моделот после fine-tuning не запира да генерира?","EOS токенот бил маскиран или изоставен во тренинг податоците",["Temperature е превисока","Моделот е премал","Batch е премал"],"Моделот никогаш не научил кога да заврши."],
["Што прави temperature 0,5?","Ја изострува распределбата кон најверојатните токени",["Ја израмнува распределбата","Го скратува одговорот","Го исклучува attention"],"Logits се делат со 0,5, разликите се зголемуваат."],
["Што задржува top-p = 0,9?","Најмалиот сет токени со збирна веројатност 0,9",["Точно 90% од речникот","10 најверојатни токени","Токени со веројатност над 0,9"],"Nucleus sampling."],
["Што е min-p?","Ги задржува токените со веројатност барем p пати максималната",["Секогаш минималниот токен","Исто како top-k со k=1","Казна за повторување"],"Се прилагодува на сигурноста на моделот."],
["За JSON излез од класификатор, кој метод на декодирање е најдобар почеток?","Greedy (temperature 0)",["Temperature 1,5","Top-p 0,99 со temperature 2","Случаен токен"],"Детерминистички и стабилен формат."]
]
}
);
