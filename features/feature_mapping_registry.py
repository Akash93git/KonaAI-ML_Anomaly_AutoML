# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides the feature classes"""
from features.p2p.anomaly_invoice_amount import InvAmt_Vndr_IQR
from features.p2p.anomaly_invoice_amount import InvAmt_Vndr_LOF
from features.p2p.anomaly_invoice_amount import InvAmt_VndrInvType_IQR
from features.p2p.anomaly_invoice_amount import InvAmt_VndrInvType_LOF
from features.p2p.anomaly_invoice_amount import InvAmt_VndrVndrCat_IQR
from features.p2p.anomaly_invoice_amount import InvAmt_VndrVndrCat_LOF
from features.p2p.anomaly_invoice_amount import InvAmt_VndrVndrCntry_IQR
from features.p2p.anomaly_invoice_amount import InvAmt_VndrVndrCntry_LOF
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYr_IQR
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYr_LOF
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYrInvType_IQR
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYrInvType_LOF
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYrVndrCat_IQR
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYrVndrCat_LOF
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYrVndrCntry_IQR
from features.p2p.anomaly_invoice_amount_yearly import VndrPostDtYrVndrCntry_LOF
from features.p2p.anomaly_invoice_benford import BenfordInv_InvType
from features.p2p.anomaly_invoice_benford import BenfordInv_InvTypeVndrCat
from features.p2p.anomaly_invoice_benford import BenfordInv_InvTypeVndrCntry
from features.p2p.anomaly_invoice_benford import BenfordInv_Vndr
from features.p2p.anomaly_invoice_benford import BenfordInv_VndrCat
from features.p2p.anomaly_invoice_benford import BenfordInv_VndrCatVndrCntry
from features.p2p.anomaly_invoice_benford import BenfordInv_VndrCntry
from features.p2p.anomaly_invoice_benford import BenfordInv_VndrInvType
from features.p2p.anomaly_invoice_benford import BenfordInv_VndrVndrCat
from features.p2p.anomaly_invoice_benford import BenfordInv_VndrVndrCntry
from features.p2p.anomaly_invoice_country import InvCntry
from features.p2p.anomaly_payment_amount import PymntAmt_Vndr_IQR
from features.p2p.anomaly_payment_amount import PymntAmt_Vndr_LOF
from features.p2p.anomaly_payment_amount import PymntAmt_VndrInvType_IQR
from features.p2p.anomaly_payment_amount import PymntAmt_VndrInvType_LOF
from features.p2p.anomaly_payment_amount import PymntAmt_VndrPayeeCntry_IQR
from features.p2p.anomaly_payment_amount import PymntAmt_VndrPayeeCntry_LOF
from features.p2p.anomaly_payment_amount import PymntAmt_VndrVndrCat_IQR
from features.p2p.anomaly_payment_amount import PymntAmt_VndrVndrCat_LOF
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYr_IQR
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYr_LOF
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYrInvType_IQR
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYrInvType_LOF
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYrPayeeCntry_IQR
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYrPayeeCntry_LOF
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYrVndrCat_IQR
from features.p2p.anomaly_payment_amount_yearly import VndrPayDtYrVndrCat_LOF
from features.p2p.anomaly_payment_benford import BendfordPymnt_VndrVndrCat
from features.p2p.anomaly_payment_benford import BenfordPymnt_BnkCntry
from features.p2p.anomaly_payment_benford import BenfordPymnt_InvType
from features.p2p.anomaly_payment_benford import BenfordPymnt_InvTypePayeeCntry
from features.p2p.anomaly_payment_benford import BenfordPymnt_InvTypeVndrCat
from features.p2p.anomaly_payment_benford import BenfordPymnt_Vndr
from features.p2p.anomaly_payment_benford import BenfordPymnt_VndrCat
from features.p2p.anomaly_payment_benford import BenfordPymnt_VndrCatPayeeCntry
from features.p2p.anomaly_payment_benford import BenfordPymnt_VndrInvType
from features.p2p.anomaly_payment_benford import BenfordPymnt_VndrPayeeCntry
from features.p2p.anomaly_payment_country import PymntCntry
from features.p2p.anomaly_payment_method import PymntMethod
from features.p2p.anomaly_po_amount import POAmt_Vndr_IQR
from features.p2p.anomaly_po_amount import POAmt_Vndr_LOF
from features.p2p.anomaly_po_amount import POAmt_VndrMtrlCd_IQR
from features.p2p.anomaly_po_amount import POAmt_VndrMtrlCd_LOF
from features.p2p.anomaly_po_amount import POAmt_VndrPayTerm_IQR
from features.p2p.anomaly_po_amount import POAmt_VndrPayTerm_LOF
from features.p2p.anomaly_po_amount import POAmt_VndrPOType_IQR
from features.p2p.anomaly_po_amount import POAmt_VndrPOType_LOF
from features.p2p.anomaly_po_amount_yearly import VndrPODtYr_IQR
from features.p2p.anomaly_po_amount_yearly import VndrPODtYr_LOF
from features.p2p.anomaly_po_amount_yearly import VndrPODtYrMtrlCd_IQR
from features.p2p.anomaly_po_amount_yearly import VndrPODtYrMtrlCd_LOF
from features.p2p.anomaly_po_amount_yearly import VndrPODtYrPayTerm_IQR
from features.p2p.anomaly_po_amount_yearly import VndrPODtYrPayTerm_LOF
from features.p2p.anomaly_po_amount_yearly import VndrPODtYrPOType_IQR
from features.p2p.anomaly_po_amount_yearly import VndrPODtYrPOType_LOF
from features.p2p.anomaly_po_benford import BenfordPO_MtrlCd
from features.p2p.anomaly_po_benford import BenfordPO_MtrlCdPymntTerm
from features.p2p.anomaly_po_benford import BenfordPO_POType
from features.p2p.anomaly_po_benford import BenfordPO_POTypeMtrlCd
from features.p2p.anomaly_po_benford import BenfordPO_POTypePymntTerm
from features.p2p.anomaly_po_benford import BenfordPO_PymntTerm
from features.p2p.anomaly_po_benford import BenfordPO_Vndr
from features.p2p.anomaly_po_benford import BenfordPO_VndrMtrlCd
from features.p2p.anomaly_po_benford import BenfordPO_VndrPOType
from features.p2p.anomaly_po_benford import BenfordPO_VndrPymntTerm
from features.p2p.anomaly_po_missing_info import MissingPOinfo
from features.te.anomaly_expense_amount import EmpTransDtLineType_IQR
from features.te.anomaly_expense_amount import EmpTransDtLineType_LOF
from features.te.anomaly_expense_amount import EmpTransDtLineTypeCountry_IQR
from features.te.anomaly_expense_amount import EmpTransDtLineTypeCountry_LOF
from features.te.anomaly_expense_amount import EmpTransDtLineTypeLocation_IQR
from features.te.anomaly_expense_amount import EmpTransDtLineTypeLocation_LOF
from features.te.anomaly_expense_amount import EmpTransDtLineTypePayType_IQR
from features.te.anomaly_expense_amount import EmpTransDtLineTypePayType_LOF
from features.te.anomaly_expense_amount import EmpTransDtLineTypeTransType_IQR
from features.te.anomaly_expense_amount import EmpTransDtLineTypeTransType_LOF
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineType_IQR,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineType_LOF,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypeCountry_IQR,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypeCountry_LOF,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypeLocation_IQR,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypeLocation_LOF,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypePayType_IQR,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypePayType_LOF,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypeTransType_IQR,
)
from features.te.anomaly_expense_approval_amt_difference import (
    ExpAprvl_EmpTransDtLineTypeTransType_LOF,
)
from features.te.anomaly_expense_benford import Benford_Emp
from features.te.anomaly_expense_benford import Benford_EmpExpCntry
from features.te.anomaly_expense_benford import Benford_EmpExpLoc
from features.te.anomaly_expense_benford import Benford_EmpPayType
from features.te.anomaly_expense_benford import Benford_EmpTransLineType
from features.te.anomaly_expense_benford import Benford_EmpTransType
from features.te.anomaly_expense_benford import Benford_ExpCntry
from features.te.anomaly_expense_benford import Benford_ExpCntryExpLoc
from features.te.anomaly_expense_benford import Benford_ExpCntryPayType
from features.te.anomaly_expense_benford import Benford_ExpCntryTransType
from features.te.anomaly_expense_benford import Benford_ExpLoc
from features.te.anomaly_expense_benford import Benford_ExpLocPayType
from features.te.anomaly_expense_benford import Benford_ExpLocTransType
from features.te.anomaly_expense_benford import Benford_PayType
from features.te.anomaly_expense_benford import Benford_TransLineType
from features.te.anomaly_expense_benford import Benford_TransLineTypeExpCntry
from features.te.anomaly_expense_benford import Benford_TransLineTypeExpLoc
from features.te.anomaly_expense_benford import Benford_TransLineTypePayType
from features.te.anomaly_expense_benford import Benford_TransLineTypeTransType
from features.te.anomaly_expense_benford import Benford_TransType
from features.te.anomaly_expense_benford import Benford_TransTypePayType
from features.te.anomaly_expense_count import ExpCount_EmpTransDtLineType_IQR
from features.te.anomaly_expense_count import ExpCount_EmpTransDtLineType_LOF
from features.te.anomaly_expense_count import ExpCount_EmpTransDtLineTypeCountry_IQR
from features.te.anomaly_expense_count import ExpCount_EmpTransDtLineTypeCountry_LOF
from features.te.anomaly_expense_count import (
    ExpCount_EmpTransDtLineTypeLocation_IQR,
)
from features.te.anomaly_expense_count import (
    ExpCount_EmpTransDtLineTypeLocation_LOF,
)
from features.te.anomaly_expense_count import ExpCount_EmpTransDtLineTypePayType_IQR
from features.te.anomaly_expense_count import ExpCount_EmpTransDtLineTypePayType_LOF
from features.te.anomaly_expense_count import (
    ExpCount_EmpTransDtLineTypeTransType_IQR,
)
from features.te.anomaly_expense_count import (
    ExpCount_EmpTransDtLineTypeTransType_LOF,
)
from features.te.anomaly_expense_pay_duration import ExpPay_EmpTransDtLineType_IQR
from features.te.anomaly_expense_pay_duration import ExpPay_EmpTransDtLineType_LOF
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypeCountry_IQR,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypeCountry_LOF,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypeLocation_IQR,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypeLocation_LOF,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypePayType_IQR,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypePayType_LOF,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypeTransType_IQR,
)
from features.te.anomaly_expense_pay_duration import (
    ExpPay_EmpTransDtLineTypeTransType_LOF,
)


FEATURE_REGISTRY = {
    "P2P": {
        "Invoices": {
            "P2PANIN904": VndrPostDtYr_IQR,
            "P2PANIN905": VndrPostDtYr_LOF,
            "P2PANIN906": VndrPostDtYrVndrCntry_IQR,
            "P2PANIN907": VndrPostDtYrVndrCntry_LOF,
            "P2PANIN908": VndrPostDtYrInvType_IQR,
            "P2PANIN909": VndrPostDtYrInvType_LOF,
            "P2PANIN910": VndrPostDtYrVndrCat_IQR,
            "P2PANIN911": VndrPostDtYrVndrCat_LOF,
            "P2PANIN921": InvCntry,
            "P2PANIN922": BenfordInv_Vndr,
            "P2PANIN923": BenfordInv_InvType,
            "P2PANIN924": BenfordInv_VndrCat,
            "P2PANIN925": BenfordInv_VndrCntry,
            "P2PANIN926": BenfordInv_VndrInvType,
            "P2PANIN927": BenfordInv_VndrVndrCat,
            "P2PANIN928": BenfordInv_VndrVndrCntry,
            "P2PANIN929": BenfordInv_InvTypeVndrCat,
            "P2PANIN930": BenfordInv_InvTypeVndrCntry,
            "P2PANIN931": BenfordInv_VndrCatVndrCntry,
            "P2PANIN9041": InvAmt_Vndr_IQR,
            "P2PANIN9051": InvAmt_Vndr_LOF,
            "P2PANIN9061": InvAmt_VndrVndrCntry_IQR,
            "P2PANIN9071": InvAmt_VndrVndrCntry_LOF,
            "P2PANIN9081": InvAmt_VndrInvType_IQR,
            "P2PANIN9091": InvAmt_VndrInvType_LOF,
            "P2PANIN9101": InvAmt_VndrVndrCat_IQR,
            "P2PANIN9111": InvAmt_VndrVndrCat_LOF,
        },
        "Payments": {
            "P2PANPY850": VndrPayDtYr_IQR,
            "P2PANPY851": VndrPayDtYr_LOF,
            "P2PANPY852": VndrPayDtYrPayeeCntry_IQR,
            "P2PANPY853": VndrPayDtYrPayeeCntry_LOF,
            "P2PANPY854": VndrPayDtYrInvType_IQR,
            "P2PANPY855": VndrPayDtYrInvType_LOF,
            "P2PANPY856": VndrPayDtYrVndrCat_IQR,
            "P2PANPY857": VndrPayDtYrVndrCat_LOF,
            "P2PANPY867": PymntMethod,
            "P2PANPY869": PymntCntry,
            "P2PANPY870": BenfordPymnt_Vndr,
            "P2PANPY871": BenfordPymnt_InvType,
            "P2PANPY872": BenfordPymnt_VndrCat,
            "P2PANPY873": BenfordPymnt_BnkCntry,
            "P2PANPY874": BenfordPymnt_VndrInvType,
            "P2PANPY875": BendfordPymnt_VndrVndrCat,
            "P2PANPY876": BenfordPymnt_VndrPayeeCntry,
            "P2PANPY877": BenfordPymnt_InvTypeVndrCat,
            "P2PANPY878": BenfordPymnt_InvTypePayeeCntry,
            "P2PANPY879": BenfordPymnt_VndrCatPayeeCntry,
            "P2PANPY8501": PymntAmt_Vndr_IQR,
            "P2PANPY8511": PymntAmt_Vndr_LOF,
            "P2PANPY8521": PymntAmt_VndrPayeeCntry_IQR,
            "P2PANPY8531": PymntAmt_VndrPayeeCntry_LOF,
            "P2PANPY8541": PymntAmt_VndrInvType_IQR,
            "P2PANPY8551": PymntAmt_VndrInvType_LOF,
            "P2PANPY8561": PymntAmt_VndrVndrCat_IQR,
            "P2PANPY8571": PymntAmt_VndrVndrCat_LOF,
        },
        "Purchase Order": {
            "P2PANPO932": VndrPODtYr_IQR,
            "P2PANPO933": VndrPODtYr_LOF,
            "P2PANPO934": VndrPODtYrPOType_IQR,
            "P2PANPO935": VndrPODtYrPOType_LOF,
            "P2PANPO936": VndrPODtYrMtrlCd_IQR,
            "P2PANPO937": VndrPODtYrMtrlCd_LOF,
            "P2PANPO938": VndrPODtYrPayTerm_IQR,
            "P2PANPO939": VndrPODtYrPayTerm_LOF,
            "P2PANPO948": MissingPOinfo,
            "P2PANPO950": BenfordPO_Vndr,
            "P2PANPO951": BenfordPO_POType,
            "P2PANPO952": BenfordPO_MtrlCd,
            "P2PANPO953": BenfordPO_PymntTerm,
            "P2PANPO954": BenfordPO_VndrPOType,
            "P2PANPO955": BenfordPO_VndrMtrlCd,
            "P2PANPO956": BenfordPO_VndrPymntTerm,
            "P2PANPO957": BenfordPO_POTypeMtrlCd,
            "P2PANPO958": BenfordPO_POTypePymntTerm,
            "P2PANPO959": BenfordPO_MtrlCdPymntTerm,
            "P2PANPO9321": POAmt_Vndr_IQR,
            "P2PANPO9331": POAmt_Vndr_LOF,
            "P2PANPO9341": POAmt_VndrPOType_IQR,
            "P2PANPO9351": POAmt_VndrPOType_LOF,
            "P2PANPO9361": POAmt_VndrMtrlCd_IQR,
            "P2PANPO9371": POAmt_VndrMtrlCd_LOF,
            "P2PANPO9381": POAmt_VndrPayTerm_IQR,
            "P2PANPO9391": POAmt_VndrPayTerm_LOF,
        },
    },
    "T&E": {
        "Expenses": {
            "FMTE1001": EmpTransDtLineType_IQR,
            "FMTE1002": EmpTransDtLineType_LOF,
            "FMTE1003": EmpTransDtLineTypePayType_IQR,
            "FMTE1004": EmpTransDtLineTypePayType_LOF,
            "FMTE1005": EmpTransDtLineTypeCountry_IQR,
            "FMTE1006": EmpTransDtLineTypeCountry_LOF,
            "FMTE1007": EmpTransDtLineTypeLocation_IQR,
            "FMTE1008": EmpTransDtLineTypeLocation_LOF,
            "FMTE1009": EmpTransDtLineTypeTransType_IQR,
            "FMTE1010": EmpTransDtLineTypeTransType_LOF,
            "FMTE1011": ExpAprvl_EmpTransDtLineType_IQR,
            "FMTE1012": ExpAprvl_EmpTransDtLineType_LOF,
            "FMTE1013": ExpAprvl_EmpTransDtLineTypePayType_IQR,
            "FMTE1014": ExpAprvl_EmpTransDtLineTypePayType_LOF,
            "FMTE1015": ExpAprvl_EmpTransDtLineTypeCountry_IQR,
            "FMTE1016": ExpAprvl_EmpTransDtLineTypeCountry_LOF,
            "FMTE1017": ExpAprvl_EmpTransDtLineTypeLocation_IQR,
            "FMTE1018": ExpAprvl_EmpTransDtLineTypeLocation_LOF,
            "FMTE1019": ExpAprvl_EmpTransDtLineTypeTransType_IQR,
            "FMTE1020": ExpAprvl_EmpTransDtLineTypeTransType_LOF,
            "FMTE1021": ExpCount_EmpTransDtLineType_IQR,
            "FMTE1022": ExpCount_EmpTransDtLineType_LOF,
            "FMTE1023": ExpCount_EmpTransDtLineTypePayType_IQR,
            "FMTE1024": ExpCount_EmpTransDtLineTypePayType_LOF,
            "FMTE1025": ExpCount_EmpTransDtLineTypeCountry_IQR,
            "FMTE1026": ExpCount_EmpTransDtLineTypeCountry_LOF,
            "FMTE1027": ExpCount_EmpTransDtLineTypeLocation_IQR,
            "FMTE1028": ExpCount_EmpTransDtLineTypeLocation_LOF,
            "FMTE1029": ExpCount_EmpTransDtLineTypeTransType_IQR,
            "FMTE1030": ExpCount_EmpTransDtLineTypeTransType_LOF,
            "FMTE1031": ExpPay_EmpTransDtLineType_IQR,
            "FMTE1032": ExpPay_EmpTransDtLineType_LOF,
            "FMTE1033": ExpPay_EmpTransDtLineTypePayType_IQR,
            "FMTE1034": ExpPay_EmpTransDtLineTypePayType_LOF,
            "FMTE1035": ExpPay_EmpTransDtLineTypeCountry_IQR,
            "FMTE1036": ExpPay_EmpTransDtLineTypeCountry_LOF,
            "FMTE1037": ExpPay_EmpTransDtLineTypeLocation_IQR,
            "FMTE1038": ExpPay_EmpTransDtLineTypeLocation_LOF,
            "FMTE1039": ExpPay_EmpTransDtLineTypeTransType_IQR,
            "FMTE1040": ExpPay_EmpTransDtLineTypeTransType_LOF,
            "FMTE1041": Benford_Emp,
            "FMTE1042": Benford_TransLineType,
            "FMTE1043": Benford_ExpCntry,
            "FMTE1044": Benford_ExpLoc,
            "FMTE1045": Benford_TransType,
            "FMTE1046": Benford_PayType,
            "FMTE1047": Benford_EmpTransLineType,
            "FMTE1048": Benford_EmpExpCntry,
            "FMTE1049": Benford_EmpExpLoc,
            "FMTE1050": Benford_EmpTransType,
            "FMTE1051": Benford_EmpPayType,
            "FMTE1052": Benford_TransLineTypeExpCntry,
            "FMTE1053": Benford_TransLineTypeExpLoc,
            "FMTE1054": Benford_TransLineTypeTransType,
            "FMTE1055": Benford_TransLineTypePayType,
            "FMTE1056": Benford_ExpCntryExpLoc,
            "FMTE1057": Benford_ExpCntryTransType,
            "FMTE1058": Benford_ExpCntryPayType,
            "FMTE1059": Benford_ExpLocTransType,
            "FMTE1060": Benford_ExpLocPayType,
            "FMTE1061": Benford_TransTypePayType,
        },
    },
}


def get_feature_class_by_pattern_id(module: str, submodule: str, pattern_id: str):
    """
    Retrieve a feature class from the FEATURE_REGISTRY based on the provided module, submodule, and pattern ID.

    Args:
        module (str): The name of the module to search within the registry.
        submodule (str): The name of the submodule to search within the module.
        pattern_id (str): The pattern identifier for the desired feature class.

    Returns:
        Any: The feature class associated with the given module, submodule, and pattern ID, or None if not found.
    """
    return FEATURE_REGISTRY.get(module, {}).get(submodule, {}).get(pattern_id)


# get feature class by module and submodule
def get_feature_classes(module: str, submodule: str):
    """
    Retrieve all feature classes for a given module and submodule.
    """
    return list(FEATURE_REGISTRY.get(module, {}).get(submodule, {}).values())


def get_pattern_id(module: str, submodule: str):
    """
    Retrieve the pattern IDs for a given module and submodule.
    """
    return list(FEATURE_REGISTRY.get(module, {}).get(submodule, {}).keys())
