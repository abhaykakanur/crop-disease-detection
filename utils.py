def format_disease_name(name):

    name = name.replace("___", " - ")

    name = name.replace("__", " ")

    name = name.replace("_", " ")

    name = name.replace("  ", " ")

    return name.title().strip()