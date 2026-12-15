from methods.softhull import SoftHull


def get_model(model_name, args, data_manager):
    name = model_name.lower()
    options = {'softhull': SoftHull, }
    return options[name](args, data_manager)
