"""Лабораторная ES-1. Консольная экспертная система."""

import argparse
import json
import operator
import sys
from pathlib import Path


# Обозначения операций в правилах JSON и их реализация в Python.
COMPARISONS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "ge": operator.ge,
    "le": operator.le,
    "in": lambda value, choices: value in choices,
}


def conditions_match(conditions, facts):
    """Проверяем условия по ответам или по уже выведенным атрибутам."""
    # Условие с неизвестным значением не срабатывает.
    return all(
        key in facts and COMPARISONS[comparison](facts[key], value)
        for key, comparison, value in conditions
    )


def read_integer(prompt, minimum, maximum=None):
    """Повторяем ввод, пока пользователь не введёт целое число в диапазоне."""
    # Пустой диапазон в базе знаний делает корректный ответ невозможным.
    if maximum is not None and minimum > maximum:
        raise ValueError(f"нижняя граница {minimum} больше верхней {maximum}")

    while True:
        raw_value = input(prompt)
        try:
            value = int(raw_value)
        except ValueError:
            print("Введите целое число.")
            continue

        if value >= minimum and (maximum is None or value <= maximum):
            return value

        if maximum is None:
            print(f"Введите число не меньше {minimum}.")
            continue
        print(f"Допустимый диапазон — от {minimum} до {maximum}.")


def ask_question(question, number):
    """Показываем один вопрос и возвращаем значение ответа для базы знаний."""
    print(f"\n{number}. {question['text']}")
    if "choices" in question:
        # Номера нужны для диалога, а правила сравнивают устойчивые коды ответов.
        choices = list(question["choices"].items())
        for index, (_, label) in enumerate(choices, start=1):
            print(f"   {index}. {label}")
        selected = read_integer("Номер ответа: ", 1, len(choices))
        return choices[selected - 1][0]

    if question.get("kind") == "text":
        # Названия датасетов вводятся свободно. Пробелы по краям удаляем.
        while True:
            value = input("Название: ").strip()
            if value:
                return value
            print("Введите непустое название.")

    # В числовом вопросе показываем границы, указанные в базе знаний.
    minimum, maximum = question["min"], question.get("max")
    limits = f"{minimum}–{maximum}" if maximum is not None else f"от {minimum}"
    return read_integer(f"Ваш ответ ({limits}): ", minimum, maximum)


def ask_group(parameters, questions, answers, asked_count):
    """Заполняем один набор ответов по списку вопросов из базы знаний."""
    for parameter in parameters:
        # Условие отдельного вопроса может опираться на ответы о текущем источнике.
        question = questions[parameter]
        if parameter not in answers and conditions_match(question.get("when", []), answers):
            asked_count += 1
            answers[parameter] = ask_question(question, asked_count)
    return asked_count


def run_dialogue(knowledge, initial_facts=None):
    """Этап Q → P. Собираем ответы, следуя блокам диалога из JSON."""
    questions = knowledge["questions"]
    # Дополнительная консультация читает копию уже известных фактов.
    answers = dict(initial_facts or {})
    source_answers = []
    asked_count = 0
    for block in knowledge["dialogue"]:
        # Проверяем условия блока по ответам, собранным на предыдущих шагах.
        if not conditions_match(block.get("when", []), answers):
            continue
        # Отдельное условие пропуска сохраняет общий порядок вопросов в базе.
        if "unless" in block and conditions_match(block["unless"], answers):
            continue

        if "repeat" not in block:
            asked_count = ask_group(block["ask"], questions, answers, asked_count)
            continue

        # Каждый исходный датасет получает свой набор ответов с теми же полями.
        source_count = answers.get(block["repeat"], 0)
        for index in range(source_count):
            print(f"\nИсходный датасет {index + 1} из {source_count}")
            facts = {}
            asked_count = ask_group(block["ask"], questions, facts, asked_count)
            source_answers.append(facts)

    return answers, source_answers


def infer_priorities(attributes, answers):
    """Этап P → A. Вычисляем важность свойств и признаки готовности."""
    priorities = {}
    for attribute in attributes:
        # Если подошло несколько правил, берём самый высокий вес.
        applicable_weights = (
            rule["weight"]
            for rule in attribute["rules"]
            if conditions_match(rule["when"], answers)
        )
        priorities[attribute["id"]] = max(applicable_weights, default=0)

    return priorities


def assess_sources(config, datasets, target_name):
    """Проверяем применимость и оцениваем каждый исходный датасет."""
    known_names = {" ".join(target_name.split()).casefold(): "Это имя целевого датасета."}
    reports = []
    for facts in datasets:
        name = facts[config["name_parameter"]]
        name_key = " ".join(name.split()).casefold()
        values = infer_priorities(config["attributes"], facts)

        # Для сокращённого опроса объясняем только проверки, по которым был ответ.
        issues = [
            item["text"]
            for item in config.get("issues", [])
            if not values[item["attribute"]] and ("question" not in item or item["question"] in facts)
        ]
        repeated_name = name_key in known_names
        if repeated_name:
            issues.append(known_names[name_key])
        known_names.setdefault(name_key, "Этот датасет уже был указан.")
        is_usable = bool(values[config["ready_attribute"]]) and not repeated_name

        # Для подходящих датасетов суммируем только оцениваемые признаки.
        criteria = [
            (attribute["label"], values[attribute["id"]])
            for attribute in config["attributes"]
            if attribute.get("scored", True) and values[attribute["id"]] > 0
        ]
        reports.append(
            {
                "name": name,
                "usable": is_usable,
                "issues": issues,
                "criteria": criteria,
                "score": sum(weight for _, weight in criteria),
            }
        )
    return reports


def show_source_assessments(reports):
    """Показываем, на каких проверках основан выбор исходных датасетов."""
    if reports:
        print("\nОценка исходных датасетов")
    for report in reports:
        if not report["usable"]:
            reasons = " ".join(report["issues"]) or "Проверьте пригодность для переноса."
            print(f"  • {report['name']} — исключён. {reasons}")
            continue

        criteria = ", ".join(f"{label} +{weight}" for label, weight in report["criteria"])
        print(f"  • {report['name']} — подходит, балл {report['score']}.")
        if criteria:
            print(f"    {criteria}")


def matches_preference(strategy, priorities):
    """Проверяем, соответствует ли стратегия явно выбранному режиму."""
    preference = strategy.get("preferred_when")
    return bool(preference) and conditions_match(preference, priorities)


def select_recommendation(recommendations, priorities):
    """Этап A → O. Выбираем применимую стратегию с наибольшим баллом."""
    # Сравниваем только допустимые планы. Явное предпочтение важнее суммы весов.
    candidates = (
        (
            matches_preference(strategy, priorities),
            sum(priorities[key] for key in strategy["supports"]),
            strategy,
        )
        for strategy in recommendations
        if conditions_match(strategy.get("requires", []), priorities)
    )
    # max сохраняет порядок базы при равенстве предпочтения и суммы.
    best = max(candidates, key=lambda candidate: candidate[:2], default=None)
    if best is None:
        raise ValueError("в базе знаний нет применимых стратегий")
    _, score, strategy = best
    return strategy, score


def show_criteria(profile, score, attributes, priorities):
    """Объясняем, какие оцениваемые признаки дали балл выбранному профилю."""
    scored_attributes = [attribute for attribute in attributes if attribute.get("scored", True)]
    total_weight = sum(priorities[attribute["id"]] for attribute in scored_attributes)
    print(f"Совпадение по критериям — {score} из {total_weight} баллов.")

    for attribute in scored_attributes:
        attribute_id = attribute["id"]
        weight = priorities[attribute_id]
        if weight > 0:
            status = "учтено" if attribute_id in profile["supports"] else "дополнить отдельно"
            print(f"  • {attribute['label']} — вес {weight}, {status}")

    if total_weight == 0:
        print("Выбор сделан по порядку применимых стратегий в базе знаний.")


def show_result(strategy, score, attributes, priorities, target_name="", ranked_sources=()):
    """Показываем рекомендацию и объясняем выбор."""
    print(f"\nРекомендация — {strategy['name']}")
    if target_name:
        print(f"Целевой датасет — {target_name}")

    # Режим стратегии определяет, сколько исходных датасетов использовать.
    source_mode = strategy.get("sources")
    selected_sources = ranked_sources[:1] if source_mode == "best" else ranked_sources
    if source_mode in ("best", "all") and selected_sources:
        names = ", ".join(report["name"] for report in selected_sources)
        print(f"Исходные датасеты для стратегии — {names}")
    print(strategy["description"])
    if matches_preference(strategy, priorities):
        print("Приоритет отдан режиму, выбранному в диалоге.")

    # У резервного плана вместо балла показываем состояние обязательных проверок.
    if not strategy["supports"]:
        print("\nГотовность к эксперименту")
        for attribute in attributes:
            if not attribute.get("scored", True) and attribute.get("readiness", True):
                status = "подтверждено" if priorities[attribute["id"]] else "требуется проверка"
                print(f"  • {attribute['label']} — {status}")
        return

    show_criteria(strategy, score, attributes, priorities)


def run_architecture_assessment(config, facts, strategy):
    """После выбора плана предлагаем дополнительный совет по архитектуре."""
    if not config or not strategy["supports"]:
        return

    # Для готовых весов важно сохранить архитектуру и подготовку входа энкодера.
    architecture_facts = dict(facts, reuse_encoder=strategy.get("reuse_encoder", False))
    print("\nДополнительная консультация по архитектуре")
    try:
        answers, _ = run_dialogue(config, architecture_facts)
    except EOFError:
        # Основной результат уже выведен. Дополнительные ответы можно пропустить.
        return
    if answers.get("architecture_help") != "yes":
        return

    # Оцениваем архитектуры тем же способом, что и стратегии обучения.
    attributes = config["attributes"]
    priorities = infer_priorities(attributes, answers)
    profile, score = select_recommendation(config["recommendations"], priorities)
    print(f"\nСовет по архитектуре — {profile['name']}")
    print(profile["description"])
    if profile["supports"]:
        show_criteria(profile, score, attributes, priorities)


def main():
    # По умолчанию читаем базу рядом со скриптом, даже при запуске из другой папки.
    parser = argparse.ArgumentParser(description="Консольная экспертная система")
    parser.add_argument(
        "--kb",
        type=Path,
        default=Path(__file__).with_name("knowledge_base.json"),
        help="путь к файлу базы знаний",
    )
    args = parser.parse_args()

    try:
        with args.kb.open(encoding="utf-8") as file:
            knowledge = json.load(file)
        if not isinstance(knowledge, dict):
            raise ValueError("ожидается JSON-объект с разделами базы знаний")

        # Заголовок и предметные правила задаёт выбранная база знаний.
        print(knowledge.get("title", parser.description))
        answers, source_answers = run_dialogue(knowledge)
        target_name = answers.get("target_name", "")
        source_reports = assess_sources(knowledge.get("source_assessment", {}), source_answers, target_name)
        # При равенстве оценок сохраняем порядок ввода исходных датасетов.
        ranked_sources = sorted(
            (report for report in source_reports if report["usable"]),
            key=lambda report: report["score"],
            reverse=True,
        )
        # Эти два факта связывают проверку отдельных датасетов с правилами стратегии.
        answers["usable_source_count"] = len(ranked_sources)
        answers["best_source_score"] = ranked_sources[0]["score"] if ranked_sources else 0
        attributes = knowledge["attributes"]
        priorities = infer_priorities(attributes, answers)
        strategy, score = select_recommendation(knowledge["recommendations"], priorities)
        show_result(strategy, score, attributes, priorities, target_name, ranked_sources)
        show_source_assessments(source_reports)
        run_architecture_assessment(knowledge.get("architecture_assessment"), answers, strategy)
    except (OSError, KeyError, TypeError, ValueError) as error:
        # Сообщаем о проблеме с файлом или его содержимым без трассировки Python.
        print(f"Ошибка базы знаний {args.kb} — {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        # Пользователь может завершить консультацию до получения результата.
        print("\nКонсультация прервана.")
        return 1

    return 0


if __name__ == "__main__":
    # Запускаем диалог только при прямом запуске файла и передаём код завершения.
    raise SystemExit(main())
