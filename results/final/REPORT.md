# Сравнение четырёх конфигураций RAG

Метрики ranking@3 считаются по 16 answerable-запросам до общего gate. Контекст — после gate по всем 20 входам. При gate-отказе LLM не вызывается, передаваемый контекст считается нулевым; в журнале сохранено представление пустого списка.

| Конфигурация | Hit@3 | Recall@3 | Precision@3 | MRR@3 | nDCG@3 | Поиск, мс | Контекст, символы | Контекст, токены E5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Baseline|1.000|1.000|0.396|0.969|0.977|5.275|967.400|395.850|
|Hybrid|1.000|1.000|0.396|0.927|0.946|5.365|948.950|385.500|
|Parent–Child|1.000|1.000|0.396|0.969|0.977|5.617|1883.550|754.800|
|Hybrid + Parent|1.000|1.000|0.396|0.927|0.946|5.882|1887.550|757.150|

Поиск: среднее по запросам от медианы трёх тёплых повторов, каждый с новым query embedding. Время загрузки модели/индекса и построения embeddings исключено. E5-токены — мера размера контекста; это не расход токенов генератора.

| Конфигурация | Верный отказ: 4 absent | Ложный отказ: 16 known | Recall источников контекста после gate |
|---|---:|---:|---:|
|Baseline|1.000|0.188|0.812|
|Hybrid|1.000|0.188|0.812|
|Parent–Child|1.000|0.188|0.812|
|Hybrid + Parent|1.000|0.188|0.812|

## Итоговые ответы: заранее выделенные 10 входов

Скорость/стоимость повторно использованного ответа не считаются новым выполнением. Тождественные вопрос, контекст и gate могут использовать один результат, что явно отмечено в answers.json. Отказы gate не являются LLM-генерациями.

| Конфигурация | Верный статус ответа/отказа | Полнота по ключевым словам (proxy) | Валидные цитаты/исход | Precision релевантных источников | Верный отказ: 2 absent | Ошибок генерации |
|---|---:|---:|---:|---:|---:|---:|
|Baseline|1.000|0.771|1.000|0.562|1.000|0.000|
|Hybrid|1.000|0.542|1.000|0.542|1.000|0.000|
|Parent–Child|1.000|0.729|1.000|0.583|1.000|0.000|
|Hybrid + Parent|1.000|0.646|1.000|0.625|1.000|0.000|

Полнота по словам — диагностическая эвристика, чувствительная к синонимам и отрицаниям; она не заменяет смысловую оценку. Валидность цитаты подтверждает наличие точной подстроки, но не логическое следование text из quote. Отдельный качественный разбор приведён в README и qualitative_review.json.

## Смысловая проверка всех 32 answerable-ответов

Не независимая и не слепая проверка по эталонным смысловым группам. Полнота и релевантность отделены от совпадения цитат с синтетическими источниками. Подробные решения — qualitative_review.json.

| Конфигурация | Соответствие цитат источникам | Полнота групп | Релевантность предложений | Полных ответов |
|---|---:|---:|---:|---:|
|Baseline|1.000|0.667|0.427|0.500|
|Hybrid|1.000|0.542|0.479|0.375|
|Parent–Child|1.000|0.688|0.469|0.500|
|Hybrid + Parent|1.000|0.604|0.500|0.375|

## Каждый тестовый запрос

| № | Тип | Эталонные разделы | Baseline: ранги / gate | Hybrid: ранги / gate |
|---|---|---|---|---|
|01|fact|DEL-WINDOW|DEL-LATE, DEL-WINDOW, CAN-ADDRESS / ответ|DEL-LATE, DEL-WINDOW, CAN-ADDRESS / ответ|
|02|paraphrase|RET-ELIG|RET-ELIG, WAR-SIZE, RET-MONEY / ответ|RET-ELIG, WAR-SIZE, RET-PROCESS / ответ|
|03|identifier|RET-PROCESS|RET-PROCESS, PUP-ID, DEL-LATE / ответ|RET-PROCESS, DEL-LATE, WAR-DEFECT / ответ|
|04|identifier|PAY-DUP|PAY-DUP, SUP-PRIV, PAY-RECEIPT / ответ|PAY-DUP, SUP-PRIV, PAY-RECEIPT / ответ|
|05|identifier|WAR-DEFECT|WAR-DEFECT, WAR-SIZE, WAR-MISSING / ответ|WAR-DEFECT, WAR-MISSING, SUP-ESC / ответ|
|06|multi|CAN-ELIG, CAN-ADDRESS|CAN-ADDRESS, CAN-ELIG, DEL-LATE / ответ|CAN-ADDRESS, CAN-ELIG, DEL-STATUS / ответ|
|07|fact|PUP-HOLD|PUP-HOLD, PUP-ID, WAR-SIZE / ответ|PUP-HOLD, PUP-ID, WAR-SIZE / ответ|
|08|multi|CAN-PAY, RET-MONEY|CAN-PAY, RET-MONEY, RET-ELIG / ответ|RET-MONEY, CAN-PAY, CAN-ELIG / ответ|
|09|identifier|PAY-PROMO|PAY-PROMO, PAY-RECEIPT, WAR-MISSING / ответ|PAY-PROMO, CAN-PAY, DEL-LATE / ответ|
|10|paraphrase|WAR-SIZE|WAR-SIZE, CAN-ADDRESS, WAR-MISSING / отказ|WAR-SIZE, WAR-MISSING, DEL-LATE / отказ|
|11|paraphrase|DEL-LATE|DEL-LATE, DEL-WINDOW, CAN-PAY / ответ|DEL-LATE, CAN-PAY, DEL-WINDOW / ответ|
|12|multi|LOY-EARN, LOY-SPEND|LOY-SPEND, LOY-EARN, WAR-SIZE / ответ|LOY-SPEND, LOY-EARN, PAY-PROMO / ответ|
|13|paraphrase|WAR-MISSING|WAR-MISSING, DEL-LATE, WAR-SIZE / ответ|WAR-MISSING, WAR-SIZE, DEL-STATUS / ответ|
|14|fact|PAY-RECEIPT|PAY-RECEIPT, RET-PROCESS, RET-MONEY / отказ|CAN-ELIG, PUP-ID, PAY-RECEIPT / отказ|
|15|identifier|DEL-STATUS|DEL-STATUS, CAN-ELIG, DEL-LATE / ответ|DEL-STATUS, CAN-ELIG, WAR-SIZE / ответ|
|16|multi|SUP-PRIV|SUP-PRIV, PUP-ID, PAY-RECEIPT / отказ|SUP-PRIV, PAY-RECEIPT, CAN-ADDRESS / отказ|
|17|absent|нет|PAY-PROMO, DEL-WINDOW, LOY-SPEND / отказ|SUP-PRIV, WAR-MISSING, PUP-HOLD / отказ|
|18|absent|нет|WAR-SIZE, WAR-MISSING, PAY-PROMO / отказ|WAR-SIZE, PAY-PROMO, DEL-WINDOW / отказ|
|19|absent|нет|LOY-SPEND, LOY-EARN, PUP-ID / отказ|LOY-SPEND, LOY-EARN, PAY-PROMO / отказ|
|20|absent|нет|RET-ELIG, DEL-LATE, WAR-SIZE / отказ|DEL-LATE, CAN-ADDRESS, DEL-WINDOW / отказ|
