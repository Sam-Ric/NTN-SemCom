#   autoencoder.py
#
#   Handles the Semantic Communication encoding and decoding logic,
#   using PyTorch and Hugging Face tools and pre-trained autoencoders.


import semcom_bridge as py_binding
from ns3ai_utils import Experiment
import sys
import traceback


# Model setup



# Sample semantic messages



# Running the experiment
exp = Experiment("ntn-semcom", "../..", py_binding, handleFinish=True)
msgInterface = exp.run(show_output=True)

try:
    while True:
        # Receive from C++ side
        msgInterface.PyRecvBegin()
        if msgInterface.PyGetFinished():
            break
        env = msgInterface.GetCpp2PyStruct()
        msgInterface.PyRecvEnd()

        # Transform data
        out_latent = [x * 2.0 for x in env.get_latent()]

        # Send to C++ side
        msgInterface.PySendBegin()
        act = msgInterface.GetPy2CppStruct()
        act.set_latent(out_latent)
        act.recon_loss = 0.0
        act.valid = 1
        msgInterface.PySendEnd()
except Exception as e:
    exc_type, exc_value, exc_traceback = sys.exc_info()
    print("Exception occurred: {}".format(e))
    print("Traceback:")
    traceback.print_tb(exc_traceback)
    exit(1)
finally:
    print("Finally exiting...")
    del exp