from papertrace.common.schema import Paragraph

P = [Paragraph(id="P1", section="Method", text="We propose a verifier that checks every claim. It uses a cross-encoder model."),
     Paragraph(id="P2", section="Results", text="The verifier improves accuracy by 5 points on the benchmark dataset.",
               role_probs={"result": 0.9, "method": 0.1, "background": 0, "objective": 0, "other": 0})]
